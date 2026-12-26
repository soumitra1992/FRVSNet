import pandas as pd
from test_common import run
if __name__ == "__main__":
    man = pd.read_csv("cache/manifest.csv")
    run("vs", "0", "cache", "raw_vitalsense", list(man.tag), "results/vitalsense_fold0", dict(HR=0.40, HRV=25.85, BR=0.56, BRV=171.39))
