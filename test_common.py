import os, sys, importlib.util
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "scoring", name + ".py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def run(ds, weights, cache_dir, raw_dir, tags, out_dir, paper):
    """ds 'vs' or 'rv'; weights '0' or 'full'; paper = dict of the paper's mean |error| for the dataset (printed for reference)"""
    from infer import FRVSNet
    card, resp = _load("score_biosppy_cardiac"), _load("score_biosppy_resp")
    net = FRVSNet.load(weights, "models", branches="cr"); os.makedirs(out_dir, exist_ok=True); rows = []
    for tag in tags:
        o = net(np.load(os.path.join(cache_dir, f"{tag}.npz"))["radar_60"]); f = os.path.join(out_dir, f"{tag}.npz")
        np.savez(f, ppg=o["ppg"].astype(np.float64), resp=o["resp"].astype(np.float64))
        rows.append(dict(rec=tag, **card.score_file(ds, raw_dir, f), **resp.score_file(ds, raw_dir, f))); print("scored", tag, flush=True)
    R = pd.DataFrame(rows)[["rec", "HR", "HRV", "BR", "BRV"]]; R.to_csv(os.path.join(out_dir, "per_recording_errors.csv"), index=False)
    A = R.copy(); K = ["HR", "HRV", "BR", "BRV"]; A[K] = A[K].abs()
    print("\nsigned error (estimate - reference): HR [bpm], HRV RMSSD [ms], BR [br/min], BRV RMSSD [ms]\n" + R.round(2).to_string(index=False))
    print("\nmean |error| over the recordings above:  " + "  ".join(f"{k} {A[k].mean():.2f}" for k in K))
    print("paper, mean |error| over the whole dataset:  " + "  ".join(f"{k} {paper[k]}" for k in K))
    return R
