import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks, savgol_filter
PPG_FS = 60
DURATION_S = 120.0
def butter_bandpass(sig, fs, lo, hi, order=4):
    """Zero-phase Butterworth band-pass in second-order-sections form. (The b/a form is ill-conditioned for
    0.1-0.5 Hz at 60 Hz and fails at 256 Hz, so SOS is used for every signal and every method.)"""
    sos = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, sig)
def highpass(sig, fs, fc=0.5, order=4):
    """Zero-phase Butterworth high-pass (SOS). Used on the 60 Hz radar input of FRVS-C (fc = 0.5 Hz, order 4)."""
    sos = butter(order, fc / (fs / 2), btype="high", output="sos")
    return sosfiltfilt(sos, sig)
def detect_ppg_peaks(sig, fs, band=(0.5, 8.0)):
    sig_dt = sig - np.mean(sig)
    sig_bp = butter_bandpass(sig_dt, fs, band[0], band[1])
    win_len = int(fs * 0.25) | 1
    sig_smooth = savgol_filter(sig_bp, window_length=max(win_len, 5), polyorder=3)
    def _peaks(x):
        min_dist = int(fs * 60 / 150)
        p, _ = find_peaks(x, distance=min_dist, prominence=0.3 * np.std(x))
        return p
    def _ibi_std(p):
        if len(p) < 3:
            return np.inf
        return np.std(np.diff(p) / fs)
    p_norm, p_inv = _peaks(sig_smooth), _peaks(-sig_smooth)
    peaks_idx = p_inv if _ibi_std(p_inv) < _ibi_std(p_norm) else p_norm
    return peaks_idx / fs
def detect_resp_peaks(sig, fs, band=(0.1, 0.5)):
    sig_dt = sig - np.mean(sig)
    sig_bp = butter_bandpass(sig_dt, fs, band[0], band[1])
    win_len = int(fs * 0.5) | 1
    sig_smooth = savgol_filter(sig_bp, window_length=max(win_len, 5), polyorder=3)
    def _peaks(x):
        min_dist = int(fs * 60 / 40)
        p, _ = find_peaks(x, distance=min_dist, prominence=0.3 * np.std(x))
        return p
    def _ibi_std(p):
        if len(p) < 3:
            return np.inf
        return np.std(np.diff(p) / fs)
    p_norm, p_inv = _peaks(sig_smooth), _peaks(-sig_smooth)
    peaks_idx = p_inv if _ibi_std(p_inv) < _ibi_std(p_norm) else p_norm
    return peaks_idx / fs
def hr_from_beats(beat_times):
    if len(beat_times) < 2:
        return np.nan
    return 60.0 / np.mean(np.diff(beat_times))
def rmssd_ms(beat_times):
    if len(beat_times) < 3:
        return np.nan
    ibi = np.diff(beat_times) * 1000.0
    return np.sqrt(np.mean(np.diff(ibi) ** 2))
def sdnn_ms(beat_times):
    if len(beat_times) < 3:
        return np.nan
    ibi = np.diff(beat_times) * 1000.0
    return np.std(ibi)
def global_lag(pred_times, gt_times, duration, fs_grid=50, max_lag_s=3.0):
    if len(pred_times) < 2 or len(gt_times) < 2:
        return 0.0
    t_grid = np.arange(0, duration, 1 / fs_grid)
    pred_imp = np.zeros_like(t_grid)
    gt_imp = np.zeros_like(t_grid)
    pred_imp[np.searchsorted(t_grid, pred_times).clip(0, len(t_grid) - 1)] = 1
    gt_imp[np.searchsorted(t_grid, gt_times).clip(0, len(t_grid) - 1)] = 1
    max_lag_n = int(max_lag_s * fs_grid)
    xcorr = np.correlate(pred_imp, gt_imp, mode="full")
    lags = np.arange(-len(gt_imp) + 1, len(pred_imp))
    center = len(xcorr) // 2
    window = slice(max(center - max_lag_n, 0), center + max_lag_n + 1)
    best = lags[window][np.argmax(xcorr[window])]
    return best / fs_grid
def beat_match(pred_times, gt_times, lag, tol_s=0.150):
    if len(pred_times) == 0 or len(gt_times) == 0:
        return np.nan, np.nan, 0
    pred_adj = pred_times - lag
    matched_gt = set()
    tp = 0
    for pt in pred_adj:
        diffs = np.abs(gt_times - pt)
        j = np.argmin(diffs)
        if diffs[j] <= tol_s and j not in matched_gt:
            matched_gt.add(j)
            tp += 1
    return tp / len(gt_times), tp / len(pred_times), tp
def full_report(pred_times, gt_times, duration):
    hr_pred, hr_gt = hr_from_beats(pred_times), hr_from_beats(gt_times)
    rmssd_pred, rmssd_gt = rmssd_ms(pred_times), rmssd_ms(gt_times)
    sdnn_pred, sdnn_gt = sdnn_ms(pred_times), sdnn_ms(gt_times)
    lag = global_lag(pred_times, gt_times, duration)
    sens, ppv, tp = beat_match(pred_times, gt_times, lag)
    def _diff(a, b):
        return abs(a - b) if not (np.isnan(a) or np.isnan(b)) else np.nan
    return dict(
        n_pred=len(pred_times), n_gt=len(gt_times),
        hr_pred=hr_pred, hr_gt=hr_gt, hr_err=_diff(hr_pred, hr_gt),
        rmssd_pred=rmssd_pred, rmssd_gt=rmssd_gt, rmssd_diff=_diff(rmssd_pred, rmssd_gt),
        sdnn_pred=sdnn_pred, sdnn_gt=sdnn_gt, sdnn_diff=_diff(sdnn_pred, sdnn_gt),
        lag_ms=lag * 1000, sens=sens, ppv=ppv, tp=tp,
    )