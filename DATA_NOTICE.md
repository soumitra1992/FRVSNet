## VitalSense sample (`raw_vitalsense/VS01/`, `cache/VS01_*.npz`)
One subject (VS01, resting and apnea recordings) of the VitalSense dataset, redistributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The `cache/` files are the same recordings resampled to 60 Hz
(radar, PPG, respiration) and are therefore a converted version of the original data.

Please cite:
1. Wu et al., VitalSense dataset, IEEE DataPort, 2025. DOI: 10.21227/wq68-sv85
2. Wu et al., Scientific Data 13:741, 2026. https://www.nature.com/articles/s41597-026-07016-6

Original data (all 24 subjects): https://dx.doi.org/10.21227/wq68-sv85

## RadVitals-10 sample (`raw_new_set/S04.mat`, `our_data_cache/S04.npz`)
One recording of RadVitals-10 (TI IWR1642/AWR1642 + DCA1000, 77 GHz), already preprocessed (200 Hz radar displacement,
belt respiration, PPG). The full dataset will be released upon acceptance of the paper. The preprocessing code is not part of this release.
