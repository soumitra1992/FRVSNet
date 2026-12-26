import pandas as pd
from test_common import run
if __name__ == "__main__":
    man = pd.read_csv("our_data_cache/manifest.csv")
    run("rv", "full", "our_data_cache", "raw_new_set", list(man.tag), "results/radvitals10_S04", dict(HR=0.85, HRV=9.82, BR=0.07, BRV=32.59))
