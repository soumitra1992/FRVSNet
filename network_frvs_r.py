import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import firwin, savgol_coeffs
FS, RESP_FS = 60, 10
FACTOR = FS // RESP_FS          # 6
BASE_CH = 8
SG_WINDOW, SG_ORDER = 15, 3
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, k=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.LeakyReLU(0.1),
            nn.Conv1d(c_out, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.LeakyReLU(0.1))
    def forward(self, x):
        return self.net(x)
class UNet1D(nn.Module):
    def __init__(self, base_ch=BASE_CH):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.enc1, self.enc2, self.enc3, self.bottleneck = ConvBlock(1, c1), ConvBlock(c1, c2), ConvBlock(c2, c3), ConvBlock(c3, c4)
        self.pool = nn.MaxPool1d(2)
        self.up3, self.dec3 = nn.ConvTranspose1d(c4, c3, 2, stride=2), ConvBlock(c3 * 2, c3)
        self.up2, self.dec2 = nn.ConvTranspose1d(c3, c2, 2, stride=2), ConvBlock(c2 * 2, c2)
        self.up1, self.dec1 = nn.ConvTranspose1d(c2, c1, 2, stride=2), ConvBlock(c1 * 2, c1)
        self.out_conv = nn.Conv1d(c1, 1, 1)
    def forward(self, x):                       # x: (B, 1, M) at 10 Hz; M is zero-padded to a multiple of 8 internally
        n = x.shape[-1]
        x = F.pad(x, (0, (-n) % 8))
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out_conv(d1)[:, :, :n]
def _poly_filter(gain=1.0):
    """FIR used by scipy.signal.resample_poly for a rate change by FACTOR (Kaiser beta=5)."""
    half = 10 * FACTOR
    h = firwin(2 * half + 1, 1.0 / FACTOR, window=("kaiser", 5.0)) * gain
    return torch.tensor(h, dtype=torch.float32), half
class FRVSR(nn.Module):
    def __init__(self, base_ch=BASE_CH, sg_window=SG_WINDOW, sg_order=SG_ORDER):
        super().__init__()
        self.net = UNet1D(base_ch)
        hd, half = _poly_filter(1.0); hu, _ = _poly_filter(float(FACTOR))
        self._half, self.sg_window, self.sg_order = half, sg_window, sg_order
        self.register_buffer("h_down", hd.view(1, 1, -1), persistent=False)
        self.register_buffer("h_up", hu.view(1, 1, -1), persistent=False)
        if sg_window:                               # Savitzky-Golay: interior = FIR; first/last w//2 samples = polynomial fit (mode='interp')
            w, o = sg_window, sg_order
            self.register_buffer("sg_h", torch.tensor(savgol_coeffs(w, o), dtype=torch.float32).view(1, 1, -1), persistent=False)
            v = np.vander(np.arange(w) - w // 2, o + 1, increasing=True)
            self.register_buffer("sg_P", torch.tensor(v @ np.linalg.pinv(v), dtype=torch.float32), persistent=False)   # (w,w) projection onto cubics
    # ---- pre / post processing (torch, shapes (B,1,.)) -------------------------------------------------------
    def decimate10(self, x):        # 60 Hz -> 10 Hz, anti-aliased
        return F.conv1d(x, self.h_down, stride=FACTOR, padding=self._half)
    def smooth10(self, x):          # SG filter on the 10 Hz radar
        if not self.sg_window:
            return x
        w, h = self.sg_window, self.sg_window // 2
        y = F.conv1d(x, self.sg_h, padding=h)
        y[..., :h] = x[..., :w] @ self.sg_P[:h].T
        y[..., -h:] = x[..., -w:] @ self.sg_P[-h:].T
        return y
    def prepare_10hz(self, radar_60):   # 60 Hz radar -> what the U-Net sees
        return self.smooth10(self.decimate10(radar_60))
    def upsample60(self, y, n):     # 10 Hz -> 60 Hz, length n
        out = F.conv_transpose1d(y, self.h_up, stride=FACTOR, padding=self._half, output_padding=FACTOR - 1)
        return out[..., :n]
    def forward(self, x):           # (B,1,N) radar @60 Hz -> (B,1,N) respiration @60 Hz
        return self.net(self.prepare_10hz(x))
    @torch.no_grad()
    def predict(self, radar_60, pad_s=0.0):
        """radar_60: 1-D array @60 Hz, the whole recording in one pass. pad_s > 0 reflect-pads at both ends and crops
        back (off by default: the benefit seen in pad sweeps came from pooling-grid alignment, not boundary handling)."""
        x = torch.as_tensor(np.asarray(radar_60, dtype=np.float32)).view(1, 1, -1)
        n, p = x.shape[-1], int(round(pad_s * FS))
        if p:
            x = F.pad(x, (p, p), mode="reflect")
        y = self.forward(x.to(next(self.parameters()).device))
        return (y[..., p:p + n] if p else y).view(-1).cpu().numpy()
    @torch.no_grad()
    def predict10(self, radar_60, pad_s=2.0):
        """Evaluation protocol: reflect-pad the 60 Hz radar by pad_s seconds, decimate + SG, run the 10 Hz U-Net and
        crop back. Returns the respiration waveform at 10 Hz (length N/6); no up-sampling is involved."""
        x = torch.as_tensor(np.asarray(radar_60, dtype=np.float32)).view(1, 1, -1)
        n, q = x.shape[-1], int(round(pad_s * FS))
        if q:
            x = F.pad(x, (q, q), mode="reflect")
        y = self.net(self.prepare_10hz(x.to(next(self.parameters()).device)))
        a = q // FACTOR
        return y[..., a:a + n // FACTOR].view(-1).cpu().numpy()
    @classmethod
    def load(cls, path, device="cpu"):
        m = cls()
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return m.to(device).eval()
if __name__ == "__main__":
    from scipy.signal import resample_poly, savgol_filter
    model = UNet1D()
    scripted = torch.jit.script(model)
    torch.jit.save(scripted, 'our_model.pt')
    m = FRVSR().eval()
    print("params", sum(p.numel() for p in m.parameters()), " out", tuple(m(torch.randn(2, 1, 7200)).shape))
    sig = np.random.randn(7200).astype(np.float32)
    s = torch.tensor(sig).view(1, 1, -1)
    d = m.decimate10(s).view(-1).numpy()
    print("decimate vs scipy  max|diff| =", np.abs(d - resample_poly(sig, 1, 6)).max())
    ref = savgol_filter(resample_poly(sig, 1, 6), SG_WINDOW, SG_ORDER)
    print("decimate+SG vs scipy  max|diff| =", np.abs(m.prepare_10hz(s).view(-1).numpy() - ref).max())
    u = m.upsample60(torch.tensor(resample_poly(sig, 1, 6)[:1200]).view(1, 1, -1).float(), 7200).view(-1).numpy()
    print("upsample vs scipy  max|diff| =", np.abs(u - resample_poly(resample_poly(sig, 1, 6)[:1200], 6, 1)).max())