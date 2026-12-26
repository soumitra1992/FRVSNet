import os
import argparse
import numpy as np
import torch
from network_frvs_c import FRVSC
from network_frvs_r import FRVSR
from common import detect_ppg_peaks, detect_resp_peaks, hr_from_beats, rmssd_ms, sdnn_ms, PPG_FS
import data as D

PAD_R = 2.0            # seconds of reflect padding for FRVS-R (evaluation protocol)
RESP_FS = 10           # FRVS-R output rate


class FRVSNet:
    """FRVS-C + FRVS-R behind one call. Either branch may be None (branch-only use)."""
    def __init__(self, card=None, resp=None, pad_c=0.0, pad_r=PAD_R):
        self.card, self.resp, self.pad_c, self.pad_r = card, resp, pad_c, pad_r

    @staticmethod
    def ckpt(prefix, weights, model_dir):
        return os.path.join(model_dir, f"{prefix}_{'full' if str(weights) == 'full' else f'fold{weights}'}.pt")

    @classmethod
    def load(cls, weights="0", model_dir=D.MODEL_DIR, prefix_c="frvsc", prefix_r="frvsr", branches="cr",
             device="cpu", pad_c=0.0, pad_r=PAD_R):
        card = FRVSC.load(cls.ckpt(prefix_c, weights, model_dir), device) if "c" in branches else None
        resp = FRVSR.load(cls.ckpt(prefix_r, weights, model_dir), device) if "r" in branches else None
        return cls(card, resp, pad_c, pad_r)

    def __call__(self, radar_60):
        out = {}
        if self.card is not None:
            out["ppg"] = self.card.predict(radar_60)
        if self.resp is not None:
            out["resp"] = self.resp.predict10(radar_60, self.pad_r)
        return out


def estimate(radar_60, net):
    out, res = net(radar_60), {}
    if "ppg" in out:
        beats = detect_ppg_peaks(out["ppg"], PPG_FS)
        res.update(ppg=out["ppg"], beat_times=beats, hr_bpm=hr_from_beats(beats), hrv_rmssd_ms=rmssd_ms(beats), hrv_sdnn_ms=sdnn_ms(beats))
    if "resp" in out:
        br = detect_resp_peaks(out["resp"], RESP_FS)
        res.update(resp=out["resp"], breath_times=br, br_bpm=hr_from_beats(br), brv_rmssd_ms=rmssd_ms(br), brv_sdnn_ms=sdnn_ms(br))
    return res


def load_radar(inp, cache_dir):
    if inp.endswith(".npy"):
        return np.load(inp)
    return np.load(inp if inp.endswith(".npz") else os.path.join(cache_dir, f"{inp}.npz"))["radar_60"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--weights", default="0", help="fold index 0-23, or 'full'")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--prefix-c", default="frvsc"); ap.add_argument("--prefix-r", default="frvsr")
    ap.add_argument("--cache-dir", default=D.CACHE_DIR)
    ap.add_argument("--pad-c", type=float, default=0.0); ap.add_argument("--pad-r", type=float, default=PAD_R)
    ap.add_argument("--out", default=None, help="optional .npz to save waveforms / beat+breath times / rates")
    a = ap.parse_args()
    a.model_dir = a.model_dir or D.MODEL_DIR
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = FRVSNet.load(a.weights, a.model_dir, a.prefix_c, a.prefix_r, device=dev, pad_c=a.pad_c, pad_r=a.pad_r)
    r = estimate(load_radar(a.input, a.cache_dir), net)
    print(f"HR  = {r['hr_bpm']:.2f} bpm           HRV RMSSD = {r['hrv_rmssd_ms']:.1f} ms  SDNN = {r['hrv_sdnn_ms']:.1f} ms")
    print(f"BR  = {r['br_bpm']:.2f} breaths/min   BRV RMSSD = {r['brv_rmssd_ms']:.0f} ms  SDNN = {r['brv_sdnn_ms']:.0f} ms")
    if a.out:
        np.savez(a.out, **r); print("saved", a.out)
