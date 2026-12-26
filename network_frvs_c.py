import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch, torch.nn as nn, torch.nn.functional as F
FS, LO, HI = 60.0, 0.8, 2.5
HPF_HZ, HPF_ORDER = 0.5, 4        # radar high-pass (zero-phase Butterworth, SOS) applied to the whole recording before the U-Net
def preprocess(radar_60):
    """Zero-phase 0.5 Hz order-4 high-pass of the 60 Hz radar."""
    sos = butter(HPF_ORDER, HPF_HZ / (FS / 2), btype="high", output="sos")
    return sosfiltfilt(sos, np.asarray(radar_60, dtype=np.float64)).astype(np.float32)
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, k=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.LeakyReLU(0.1),
            nn.Conv1d(c_out, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.LeakyReLU(0.1))
    def forward(self, x):
        return self.net(x)
class UNet1D(nn.Module):
    def __init__(self, base_ch=16):
        super().__init__(); c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.enc1, self.enc2, self.enc3, self.bottleneck = ConvBlock(1, c1), ConvBlock(c1, c2), ConvBlock(c2, c3), ConvBlock(c3, c4); self.pool = nn.MaxPool1d(2)
        self.up3, self.dec3 = nn.ConvTranspose1d(c4, c3, 2, stride=2), ConvBlock(c3 * 2, c3)
        self.up2, self.dec2 = nn.ConvTranspose1d(c3, c2, 2, stride=2), ConvBlock(c2 * 2, c2)
        self.up1, self.dec1 = nn.ConvTranspose1d(c2, c1, 2, stride=2), ConvBlock(c1 * 2, c1); self.out_conv = nn.Conv1d(c1, 1, 1)
    def forward(self, x):
        n = x.shape[-1]; x = F.pad(x, (0, (-n) % 8)); e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1)); d2 = self.dec2(torch.cat([self.up2(d3), e2], 1)); d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out_conv(d1)[:, :, :n], b
class FRVSC(nn.Module):
    def __init__(self, base_ch=16, win=600, hop=100, bw=0.3, soft=0.05, center="spec", kappa=3.0):
        super().__init__(); self.unet = UNet1D(base_ch); c = base_ch * 8; self.win, self.hop, self.bw, self.soft, self.center, self.kappa = win, hop, bw, soft, center, kappa
        self.head = nn.Sequential(nn.Conv1d(c, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 64, 3, padding=2, dilation=2), nn.ReLU(), nn.Conv1d(64, 64, 3, padding=4, dilation=4), nn.ReLU(), nn.Conv1d(64, 1, 1))
        self.register_buffer("window", torch.hann_window(win))
    def forward(self, x):                                   # x (B,1,N) -> filtered (B,1,N), raw (B,1,N), f0 (B,1,N) in Hz
        n = x.shape[-1]; raw, b = self.unet(x)
        f0 = (LO + (HI - LO) * torch.sigmoid(F.interpolate(self.head(b), size=n, mode="linear", align_corners=False)))
        S = torch.stft(raw[:, 0], self.win, self.hop, self.win, self.window, center=True, return_complex=True)         # (B, F, T)
        fr = torch.fft.rfftfreq(self.win, 1.0 / FS).to(x.device); m = ((fr >= LO) & (fr <= HI)).to(S.dtype.to_real() if hasattr(S.dtype, "to_real") else torch.float32)
        if self.center == "spec":
            P = (S.abs() ** 2) * m[None, :, None]; P = P / (P.sum(1, keepdim=True) + 1e-8); W = P ** self.kappa; W = W / (W.sum(1, keepdim=True) + 1e-8)
            fc = (W * fr[None, :, None]).sum(1)                                            # (B,T) soft arg-max
            fc = F.avg_pool1d(F.pad(fc[:, None], (1, 1), mode="replicate"), 3, 1)[:, 0]    # 3-frame smoothing
        else:
            idx = (torch.arange(S.shape[-1], device=x.device) * self.hop).clamp(max=n - 1); fc = f0[:, 0][:, idx]
        M = torch.sigmoid((self.bw - (fr[None, :, None] - fc[:, None, :]).abs()) / self.soft) * m[None, :, None]
        y = torch.istft(S * M, self.win, self.hop, self.win, self.window, center=True, length=n)
        return y[:, None], raw, f0
    @torch.no_grad()
    def predict(self, radar_60):
        x = torch.as_tensor(preprocess(radar_60)).view(1, 1, -1); return self(x)[0].view(-1).numpy()
    @classmethod
    def load(cls, path, device="cpu", **kw):
        m = cls(**kw); m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); return m.to(device).eval()