#!/usr/bin/env python3
"""Run the submission using only bundled models (no model download)."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from weights import FILES, ROOT, check_weights, digest, unpack_vendor

def prepare_bundle():
    unpack_vendor()
    if all((ROOT / k).is_file() and digest(ROOT / k) == sha for k, (_, sha) in FILES.items()):
        return
    archive = BytesIO()
    for i in (1, 2, 3):
        p = ROOT / f"model-weights.part{i:02d}"
        if not p.is_file():
            raise SystemExit(f"Missing bundled file: {p.name}. Download the complete main ZIP.")
        archive.write(p.read_bytes())
    archive.seek(0)
    with ZipFile(archive) as z:
        if len(z.namelist()) != len(FILES) or set(z.namelist()) != set(FILES):
            raise SystemExit("Unexpected model archive contents.")
        for relative, (_, expected) in FILES.items():
            payload = z.read(relative)
            if sha256(payload).hexdigest() != expected:
                raise SystemExit(f"Model SHA-256 mismatch: {relative}")
            path = ROOT / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
    check_weights()

if __name__ == "__main__":
    prepare_bundle()
    from denoise import main
    main()
