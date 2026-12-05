from pathlib import Path
import hashlib
import torch
import yaml
from .tflocoformer_separator import TFLocoformerSeparator

HERE = Path(__file__).resolve().parent
SHA = '6ffa518f2b73bed289e38349366eb777c94b9130acc32bf4c085cb049d9d1666'

class DNSModel(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        config = yaml.safe_load((HERE / 'config.yaml').read_text())
        assert config['encoder_conf'] == config['decoder_conf']
        self.sep = TFLocoformerSeparator(**config['separator_conf']).to(device)
        self.nfft, self.hop = config['encoder_conf']['n_fft'], config['encoder_conf']['hop_length']
        self.register_buffer('window', torch.hann_window(self.nfft, device=device))

    def forward(self, x):
        std = x.std(dim=-1, keepdim=True)
        safe_std = std.clamp_min(1e-8)
        spec = torch.stft(x / safe_std, self.nfft, self.hop, window=self.window,
                          return_complex=True).transpose(-1, -2)
        pred = self.sep(spec)[:, 0].transpose(-1, -2)
        y = torch.istft(pred, self.nfft, self.hop, window=self.window, length=x.shape[-1])
        return torch.where(std > 1e-8, y * std, x)

def load_model(device, checkpoint=None, cpu_flash=False):
    model = DNSModel(device)
    weights = checkpoint or HERE / 'dns2020.pth'
    if checkpoint is None:
        with weights.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != SHA:
                raise ValueError('DNS checkpoint does not match published Git LFS SHA256')
    state = torch.load(weights, map_location='cpu', weights_only=True)
    if 'model' in state and isinstance(state['model'], dict):
        state = state['model']
    if any(k.startswith('separator.') for k in state):
        state = {k.removeprefix('separator.'): v for k,v in state.items() if k.startswith('separator.')}
    model.sep.load_state_dict(state, strict=True)
    if cpu_flash and torch.device(device).type == "cpu":
        for module in model.modules():
            if hasattr(module, "flash_attention_config"):
                module.flash_attention_config.update(enable_flash=True)
    return model.eval()

