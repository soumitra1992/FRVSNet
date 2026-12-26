# FRVSNet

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

## Data and licenses

Code and checkpoints: MIT (`LICENSE`). The VitalSense sample is CC BY 4.0 and must be cited, see `DATA_NOTICE.md`.

## Citation

Please cite the FRVSNet paper (details to be added upon publication) and the VitalSense dataset papers listed in `DATA_NOTICE.md`.
