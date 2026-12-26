import os, sys, glob, re, argparse, warnings
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import numpy as np, pandas as pd
from scipy import signal
from scipy.io import loadmat
from scipy.signal import resample_poly
from biosppy.signals import ppg as bp_ppg, tools as bp_tools
warnings.filterwarnings("ignore")
TASK = "resp"
FS_RADAR, FS_PPG, FS_RESP, EDGE, IBI_TOL, P0 = 200.0, 60.0, 10.0, 2.0, 0.25, -5.0
BEAT_WINDOW, MIN_DELAY = 1.5, 0.4                       # PPG detector
RESP_BAND, GATE_FRAC, GATE_SPACING = (0.1, 0.5), 0.35, 1.5   # breath detector
PRE_BAND = (0.08, 0.6)                                  # belt reference is detrended and band-passed like the protocol before detection


# ---------------------------------------------------------------- BioSPPy detectors
def bp(x, fs, lo, hi, order=4): return signal.sosfiltfilt(signal.butter(order, [lo, hi], "bandpass", fs=fs, output="sos"), x)
def idx_to_t(fi, t): return np.interp(fi, np.arange(len(t)), t)
def parab(x, i):
    if 0 < i < len(x) - 1:
        a, b, c = x[i - 1], x[i], x[i + 1]; d = a - 2 * b + c
        return i + (0.5 * (a - c) / d if d != 0 else 0.0)
    return float(i)


def ppg_beats(ppg, offset):
    """beat times (s) of a PPG waveform at 60 Hz; offset = time of its first sample"""
    try:
        f, _, _ = bp_tools.filter_signal(signal=np.asarray(ppg, float), ftype="butter", band="bandpass", order=4, frequency=[1, 8], sampling_rate=FS_PPG)
        pk = np.asarray(bp_ppg.find_onsets_elgendi2013(signal=f, sampling_rate=FS_PPG, beatwindow=BEAT_WINDOW, mindelay=MIN_DELAY)[0], float)
    except Exception: return np.array([])
    return pk / FS_PPG + offset


def breath_times(x, fs, t):
    """breath (peak) times (s) of a respiration waveform sampled at fs with time axis t"""
    try:
        x = np.asarray(x, float); f = bp(x - x.mean(), fs, *RESP_BAND, 2); zc = np.asarray(bp_tools.zero_cross(signal=f, detrend=True)[0], int)
        up = zc[f[np.minimum(zc + 1, len(f) - 1)] > f[zc]]; pk = np.array([a + int(np.argmax(f[a:b + 1])) for a, b in zip(up[:-1], up[1:]) if b > a], int)
        if len(pk) > 2:
            rise = np.array([f[q] - f[l:q + 1].min() for l, q in zip(np.r_[0, pk[:-1]], pk)]); loc = pd.Series(rise).rolling(9, center=True, min_periods=3).median().values
            k = ~(rise < GATE_FRAC * loc); pk, rise = pk[k], rise[k]; keep = []
            for i in np.argsort(-rise):
                if all(abs(pk[i] - pk[j]) >= GATE_SPACING * fs for j in keep): keep.append(i)
            pk = pk[sorted(keep)]
        return idx_to_t(np.array([parab(f, i) for i in pk], float), t)
    except Exception: return np.array([])


# ---------------------------------------------------------------- protocol parts (windows, motion masks, interval rule)
def radar_motion_mask(x, vel_min=15.0, rel=3.0, pad=5.0):
    v = np.abs(np.gradient(signal.savgol_filter(x, 41, 2), 1 / FS_RADAR)); k = int(pad * FS_RADAR)
    typ = np.median(pd.Series(v).rolling(int(4 * FS_RADAR), center=True, min_periods=1).max().values)
    return np.convolve((v > max(vel_min, rel * typ)).astype(float), np.ones(2 * k + 1), "same") > 0


def belt_motion_mask(tb, xb, pad=5.0):
    hp = xb - signal.medfilt(xb, 51); s = 1.4826 * np.median(np.abs(hp)); k = int(pad / np.median(np.diff(tb)))
    return np.convolve((np.abs(hp) > max(2.5, 8 * s)).astype(float), np.ones(2 * k + 1), "same") > 0


def interval_stats(ev, a, b, bad):
    e = ev[(ev >= a) & (ev <= b)]; iv = np.diff(e); nan = dict(rate=np.nan, sd=np.nan, rmssd=np.nan)
    if len(iv) < 4: return nan
    ok = ~bad(e[:-1]) & ~bad(e[1:]); med = pd.Series(np.where(ok, iv, np.nan)).rolling(7, center=True, min_periods=3).median().values; ok &= np.abs(iv - med) <= IBI_TOL * med
    if ok.sum() < 3: return nan
    v = iv[ok] * 1e3; pair = ok[:-1] & ok[1:]; d = np.diff(iv * 1e3)[pair]
    return dict(rate=60e3 / v.mean(), sd=np.std(v, ddof=1), rmssd=np.sqrt(np.mean(d ** 2)) if len(d) else np.nan)


def load_recording(ds, raw, tag):
    """-> radar displacement d (200 Hz), belt xb, belt time tb, reference beats pb (BioSPPy)"""
    if ds == "vs":
        s, sc = tag.split("_"); r = loadmat(f"{raw}/{s}/{s}_{sc}.mat", struct_as_record=False, squeeze_me=True); m = loadmat(f"{raw}/{s}/{s}_{sc}_Mindray.mat", struct_as_record=False, squeeze_me=True)
        d = resample_poly(np.asarray(r["VitalSig"], float).ravel(), 3, 5); xb = np.asarray(m["respiration"], float).ravel(); fsb = 256.0
        pb = ppg_beats(np.asarray(m["pleth"], float).ravel(), 0.0)
    else:
        m = loadmat(f"{raw}/{tag}.mat"); d = m["radar"].ravel().astype(float); xb = m["respiration"].ravel().astype(float); fsb = 10.0
        p = m["ppg"].ravel().astype(float); ok = np.where(~np.isnan(p))[0]; pb = ppg_beats(p[ok[0]:ok[-1] + 1], P0 + ok[0] / FS_PPG)
    return d, np.arange(len(d)) / FS_RADAR, xb, np.arange(len(xb)) / fsb, fsb, pb


def score_file(ds, raw, f):
    """signed errors (estimate - reference)"""
    z = np.load(f) if isinstance(f, str) else f; tag = os.path.basename(f)[:-4] if isinstance(f, str) else None
    d, t, xb, tb, fsb, pb = load_recording(ds, raw, tag if tag else z["tag"])
    mr, mb = radar_motion_mask(d), belt_motion_mask(tb, xb); bad = lambda tt: (np.interp(tt, t, mr.astype(float)) > 0) | (np.interp(tt, tb, mb.astype(float)) > 0)
    TS, TE = max(t[0], tb[0], pb[0]), min(t[-1], tb[-1], pb[-1]); A0, A1 = TS + EDGE, TE - EDGE
    B = interval_stats(breath_times(bp(signal.detrend(xb), fsb, *PRE_BAND, 2), fsb, tb), A0, A1, bad); x = np.asarray(z["resp"], float)
    R = interval_stats(breath_times(x - x.mean(), FS_RESP, np.arange(len(x)) / FS_RESP), A0, A1, bad); out = dict(BR=R["rate"] - B["rate"], BRV=R["rmssd"] - B["rmssd"])
    return out


# ---------------------------------------------------------------- driver
def mats_to_npz(mats, tmp):
    """classical .mat files -> temporary npz folders; returns {method: {ds: folder}}"""
    import shutil
    pred = {}
    for f in sorted(glob.glob(os.path.join(mats, "*.mat"))):
        mo = re.match(r"(vitalsense|newset)_(.+)\.mat$", os.path.basename(f), re.I)
        if not mo: continue
        ds = "vs" if mo.group(1).lower() == "vitalsense" else "rv"; m = loadmat(f, squeeze_me=True); name = str(np.asarray(m["method"]).ravel()[0]) if "method" in m else mo.group(2)
        d = os.path.join(tmp, name, ds); os.makedirs(d, exist_ok=True); st = np.atleast_1d(m["status"]) if "status" in m else ["ok"] * len(m["tags"])
        for i, tag in enumerate(np.atleast_1d(m["tags"])):
            h, r = np.asarray(m["heart"][i], float), np.asarray(m["resp"][i], float)
            if str(st[i]).strip().lower() == "ok" and np.all(np.isfinite(h)) and np.all(np.isfinite(r)): np.savez(os.path.join(d, f"{tag}.npz"), ppg=h, resp=signal.decimate(r, 6, zero_phase=True))
            else: print("skipped:", name, tag)
        pred.setdefault(name, {})[ds] = d
    return pred


def main():
    here = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=here, help="folder with results_*"); ap.add_argument("--mats", default=os.path.join(here, "estimates_mat")); ap.add_argument("--vs-raw", default=os.path.join(here, "raw_vitalsense"))
    ap.add_argument("--rv-raw", default=os.path.join(here, "raw_new_set")); ap.add_argument("--out", default=os.path.join(here, "biosppy_scores_" + TASK)); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    M = {}
    for d in sorted(glob.glob(os.path.join(a.root, "results_*"))):
        pick = lambda pat: next(iter(sorted(glob.glob(os.path.join(d, pat)))), "-")
        if os.path.isdir(d): M[os.path.basename(d)[8:]] = {"vs": pick("preds_vs24*"), "rv": pick("preds_crossdataset*")}
    import tempfile, shutil; tmp = tempfile.mkdtemp(prefix="classical_npz_")
    if os.path.isdir(a.mats): M.update(mats_to_npz(a.mats, tmp))
    if not M: sys.exit("no results_* folders and no estimates_mat folder found")
    rows = []
    nat = lambda k: [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", k)]
    for m, v in sorted(M.items(), key=lambda kv: nat(kv[0])):
        for ds, raw, pat in (("vs", a.vs_raw, "VS*.npz"), ("rv", a.rv_raw, "S*.npz")):
            P = v.get(ds, "-"); files = sorted(glob.glob(os.path.join(P, pat))) if P != "-" else []
            for f in files:
                try: rows.append(dict(method=m, ds=ds, rec=os.path.basename(f)[:-4], **score_file(ds, raw, f)))
                except Exception as e: print("failed:", m, ds, os.path.basename(f), repr(e)[:80])
            print("done", m, ds, len(files), "recordings", flush=True)
    nat = lambda k: [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", k)]
    shutil.rmtree(tmp, ignore_errors=True); R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, f"per_recording_{TASK}.csv"), index=False); K = ["HR", "HRV"] if TASK == "cardiac" else ["BR", "BRV"]; A = R.copy(); A[K] = A[K].abs()
    mu, sd, n = A.groupby(["ds", "method"])[K].mean(), A.groupby(["ds", "method"])[K].std(ddof=1), A.groupby(["ds", "method"]).size(); pd.concat({"mean": mu, "sd": sd}, axis=1).round(2).to_csv(os.path.join(a.out, f"summary_{TASK}.csv"))
    unit = {"HR": "HR (bpm)", "HRV": "HRV (ms)", "BR": "BR (bpm)", "BRV": "BRV (ms)"}
    for ds, title in (("vs", "VitalSense"), ("rv", "RadVitals-10")):
        if ds not in mu.index.get_level_values(0): continue
        m_, s_ = mu.loc[ds], sd.loc[ds]; T = pd.DataFrame({unit[k]: ["--" if np.isnan(m_.loc[i, k]) else f"{m_.loc[i, k]:.2f} ± {s_.loc[i, k]:.2f}" for i in m_.index] for k in K}, index=m_.index); T = T.loc[sorted(T.index, key=nat)]; T.insert(0, "n", n.loc[ds].reindex(T.index).values)
        print(f"\n{title}: mean ± SD of |error| over n recordings (BioSPPy detectors)"); print(T.to_string())


if __name__ == "__main__":
    main()
