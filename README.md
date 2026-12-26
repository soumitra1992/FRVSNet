# FRVSNet

FRVSNet maps FMCW radar chest motion to a PPG waveform (FRVS-C, cardiac branch) and a respiration waveform (FRVS-R, respiratory branch)
in one forward pass; HR, HRV, BR and BRV are derived from these waveforms. This repository contains the inference code, the pretrained
checkpoints needed to check **one fold per dataset**, and the scoring code of the paper. **Training code is not released.**

## What is included

| Item | Content |
|---|---|
| `network_frvs_c.py`, `network_frvs_r.py`, `infer.py` | model definitions and the `FRVSNet` wrapper (inference only) |
| `models/` | `frvsc_fold0.pt`, `frvsr_fold0.pt` (VS01 held out, trained on the other 23 subjects) and `frvsc_full.pt`, `frvsr_full.pt` (trained on all 24 VitalSense subjects, used for RadVitals-10) |
| `raw_vitalsense/VS01`, `cache/` | VitalSense subject VS01 (resting and apnea), raw and resampled to 60 Hz |
| `raw_new_set/S04.mat`, `our_data_cache/` | one RadVitals-10 recording (S04), already preprocessed |
| `scoring/` | BioSPPy scorers used for every number in the paper (cardiac and respiratory) |
| `test_vitalsense.py`, `test_radvitals10.py` | one test per dataset |

## Setup

```
pip install -r requirements.txt
```

## Run

```
python test_vitalsense.py      # VitalSense, fold 0 (VS01 held out): 2 recordings
python test_radvitals10.py     # RadVitals-10, cross-dataset (no retraining): 1 recording
python infer.py --input VS01_Resting --weights 0     # quick-look rates; --input accepts a cache tag, an .npz (radar_60) or a .npy of 60 Hz radar
```

Each test writes the predicted waveforms (`ppg` at 60 Hz, `resp` at 10 Hz) and `per_recording_errors.csv` to `results/`.
Everything runs on CPU in a few seconds.

## Scoring protocol (BioSPPy)

- PPG beats: `biosppy.signals.ppg.find_onsets_elgendi2013` on the 1-8 Hz band-passed PPG (beat window 1.5 s, minimum delay 0.4 s), for the reference and the estimate.
- Breaths: 0.1-0.5 Hz band-pass, zero crossings, one peak per cycle, gating (rise >= 0.35x local median, spacing >= 1.5 s); the belt reference is band-passed 0.08-0.6 Hz first.
- Radar and belt motion masks (5 s padding); the first and last 2 s are excluded.
- An interval is accepted if it lies within 25 % of the median of its 7 neighbours; at least 3 valid intervals are required.
- Error = estimate - reference. HR, BR in beats or breaths per minute, HRV and BRV as RMSSD in ms. The paper reports mean +- SD of the absolute error.

## Results

The paper numbers are means over **all** recordings (VitalSense: 24 subjects, 48 recordings, leave-one-subject-out; RadVitals-10: 10 recordings).
This repository lets you check one fold per dataset. The shipped subject and recording were **not** chosen for being the best: they are the ones whose
errors are closest to the cohort median over HR, HRV, BR and BRV, so they are representative. Their errors, signed (estimate - reference):

| Sample | HR [bpm] | HRV [ms] | BR [br/min] | BRV [ms] |
|---|---|---|---|---|
| VS01 resting (fold 0) | -0.07 | -30.38 | -0.15 | -1.26 |
| VS01 apnea (fold 0) | -0.08 | -18.53 | -0.37 | 202.18 |
| VS01 mean abs. error | 0.07 | 24.45 | 0.26 | 101.72 |
| **VitalSense, paper (24 folds, 48 recordings)** | 0.40 +- 0.60 | 25.85 +- 21.25 | 0.56 +- 0.98 | 171.39 +- 184.21 |
| RadVitals-10 S04 | -0.52 | -5.67 | 0.00 | -13.18 |
| **RadVitals-10, paper (10 recordings)** | 0.85 +- 0.61 | 9.82 +- 7.56 | 0.07 +- 0.08 | 32.59 +- 25.07 |


## Data and licenses

Code and checkpoints: MIT (`LICENSE`). The VitalSense sample is CC BY 4.0 and must be cited, see `DATA_NOTICE.md`.

## Citation

Please cite the FRVSNet paper (details to be added upon publication) and the VitalSense dataset papers listed in `DATA_NOTICE.md`.
