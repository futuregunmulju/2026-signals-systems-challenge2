#!/usr/bin/env python3
"""Course Round 2 inference: preserve filenames and exact 3 s waveform layout."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import correlate, correlation_lags
from weights import check_weights
from vendor_tfloco.model import load_model

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor_mpsenet"
sys.path.insert(0, str(VENDOR))
from env import AttrDict
from models.model import MPNet
from transforms import mag_pha_stft, mag_pha_istft

RATE, LENGTH = 16000, 48000

def align_for_blend(x,y):
    co=correlate(x,y,mode='full',method='fft')
    lags=correlation_lags(len(x),len(y),'full')
    ix=np.flatnonzero(abs(lags)<=160)
    lag=int(lags[ix[np.argmax(abs(co[ix]))]])
    z=np.zeros_like(x)
    if lag>=0:z[:len(x)-lag]=x[lag:]
    else:z[-lag:]=x[:len(x)+lag]
    a,p,q=float(z@y),float(z@z),float(y@y)
    gain=a/max(p,1e-9); cos=abs(a)/max(math.sqrt(p*q),1e-9)
    return z*np.float32(gain) if .25<=abs(gain)<=4 else y,float(np.clip(cos,0,1))

# Final ensemble: plain waveform average, weights = 13 equal slots (found by greedy forward selection on our own eval set)
FT_SHA = {
    "finetuned/g_b2_best.pt": "fc7769bd6c1fa5b72d4dd8ea7e5906d81eb57ace425b26a71f4571cc62fef5ca",
    "finetuned/g_b2_final.pt": "b4c1148cd677c85bd6f3225add1e71637d97fe10bf8f84035ff2f58875097f9a",
}
W = {"dns": 1, "b2_best": 1, "b2_final": 2, "moss": 1, "tf": 8}  # /13


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default=ROOT / "input")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "output")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    out = args.output_dir.resolve()
    inp = args.input_dir.resolve()
    if inp == out:
        parser.error("input and output directories must differ")
    files = sorted(f for f in inp.iterdir() if f.is_file() and f.suffix.lower() == ".wav")
    if not files:
        parser.error(f"No WAV files in {inp}")
    if out.exists() and any(f.suffix.lower() == ".wav" for f in out.iterdir()):
        parser.error(f"Output already contains WAV files; use an empty folder: {out}")
    formats = [sf.info(f) for f in files]
    for f, info in zip(files, formats):
        if info.samplerate != RATE or info.channels != 1 or info.frames != LENGTH or info.format != "WAV":
            parser.error(f"{f.name}: expected mono WAV, {RATE} Hz, {LENGTH} samples")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    check_weights()
    from clearvoice import ClearVoice
    from unittest.mock import patch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    torch.set_num_threads(args.threads)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    ckpt = VENDOR / "best_ckpt" / "g_best_dns"
    expected = (VENDOR / "best_ckpt" / "SHA256.txt").read_text().strip()
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Checkpoint SHA256 mismatch")
    cfg = AttrDict(json.loads((VENDOR / "best_ckpt" / "config.json").read_text()))
    spec = cfg.n_fft, cfg.hop_size, cfg.win_size, cfg.compress_factor
    model = MPNet(cfg).to(device).eval()
    model.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu")["generator"])
    def load_ft(rel):
        from io import BytesIO
        parts = sorted((ROOT / "finetuned").glob(Path(rel).stem + ".part*"))
        if not parts:
            raise SystemExit(f"Missing fine-tuned weight parts for {rel}")
        blob = b"".join(p.read_bytes() for p in parts)
        if hashlib.sha256(blob).hexdigest() != FT_SHA[rel]:
            raise RuntimeError(f"Checkpoint SHA256 mismatch: {rel}")
        m = MPNet(cfg).to(device).eval()
        m.load_state_dict(torch.load(BytesIO(blob), weights_only=True, map_location="cpu")["generator"])
        return m
    mp_models = {"dns": model, "b2_best": load_ft("finetuned/g_b2_best.pt"), "b2_final": load_ft("finetuned/g_b2_final.pt")}
    os.chdir(ROOT)  # ClearVoice 0.1.2 resolves checkpoint_dir from cwd.
    if device == "cpu":
        with patch.object(torch.backends.mps, "is_available", return_value=False):
            moss = ClearVoice(task="speech_enhancement", model_names=["MossFormerGAN_SE_16K"])
    else:
        moss = ClearVoice(task="speech_enhancement", model_names=["MossFormerGAN_SE_16K"])
    if torch.device(moss.models[0].device).type != device:
        raise RuntimeError(f"MossFormerGAN did not initialize on {device}")
    tf = load_model(device, cpu_flash=True)
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for f, info in zip(files, formats):
            wave, _ = sf.read(f, dtype="float32")
            if not bool(np.isfinite(wave).all()):
                raise ValueError(f"Input contains invalid samples: {f.name}")
            x = torch.from_numpy(wave).to(device)
            rms = x.square().mean().sqrt()
            y = wave
            if float(rms) > 1e-8:
                mag, pha, _ = mag_pha_stft((x / rms)[None, :], *spec)
                acc = np.zeros(LENGTH, dtype=np.float64)
                for k, net in mp_models.items():
                    amp, phase, _ = net(mag, pha)
                    o = (mag_pha_istft(amp, phase, *spec)[0] * rms).cpu().numpy()
                    if o.shape != (LENGTH,) or not np.isfinite(o).all():
                        raise ValueError(f"Invalid MP-SENet({k}) output for {f.name}")
                    acc += W[k] * o
                m = np.asarray(moss(wave[None, :]), dtype="float32").reshape(-1)
                if m.shape != (LENGTH,) or not np.isfinite(m).all():
                    raise ValueError(f"Invalid MossFormer output for {f.name}")
                acc += W["moss"] * m
                u = tf(x[None, :])[0].cpu().numpy()
                if u.shape != (LENGTH,) or not np.isfinite(u).all():
                    raise ValueError(f"Invalid TF-Locoformer output for {f.name}")
                acc += W["tf"] * u
                y = (acc / sum(W.values())).astype(np.float32)
            if y.shape != (LENGTH,) or not bool(np.isfinite(y).all()):
                raise ValueError(f"Invalid output for {f.name}")
            end = 32767 / 32768 if info.subtype == "PCM_16" else 1.0
            output = out / f.name
            sf.write(output, np.clip(y, -1, end), RATE, subtype=info.subtype, format="WAV")
            saved = sf.info(output)
            assert (saved.samplerate, saved.channels, saved.frames, saved.subtype) == (RATE, 1, LENGTH, info.subtype)
    assert {x.name for x in out.iterdir() if x.suffix.lower() == ".wav"} == {x.name for x in files}
    print(f"Completed: {len(files)} WAV files on {device}")

if __name__ == "__main__":
    main()
