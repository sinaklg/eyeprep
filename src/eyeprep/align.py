"""Align eye-tracking samples with the calibration video's target trajectory."""
import warnings

import numpy as np
import pandas as pd

from .preprocessing import make_mask


# ---- messages --------------------------------------------------------------------------
def find_message(physioevents: pd.DataFrame, message: str) -> float:
    """EyeLink time (ms) of a message in a physioevents table. Exactly one match required."""
    msg = physioevents["message"].astype("string").str.strip()
    hits = physioevents.loc[msg == message, "onset"]
    if len(hits) == 0:
        found = sorted(set(msg.dropna()) - {""})[:20]
        raise ValueError(f"Message {message!r} not found. Messages present: {found}")
    if len(hits) > 1:
        raise ValueError(f"Message {message!r} found {len(hits)} times at {hits.tolist()}")
    return float(hits.iloc[0])


def check_onset(t_start: float, t_onset: float, tr: float, n_dummy_tr: int, tol_ms: float = 50) -> float:
    """
    Video onset should come n_dummy_tr TRs after the run start message.
    Returns the deviation in ms (warns above tol_ms).
    """
    deviation = (t_onset - t_start) - n_dummy_tr * tr * 1000
    if abs(deviation) > tol_ms:
        warnings.warn(
            f"Video onset is {(t_onset - t_start) / 1000:.3f} s after run start, expected "
            f"{n_dummy_tr} x {tr} = {n_dummy_tr * tr:.3f} s ({deviation:+.0f} ms)"
        )
    return deviation


# ---- targets on the eye-tracker clock -------------------------------------------------
def _frame_index(timestamps, targets: pd.DataFrame, t_onset: float, lag_ms: float = 0.0):
    """Video frame on screen at each EyeLink timestamp (ms), and whether it is inside the video."""
    timestamps = np.asarray(timestamps, dtype=float)
    frame_s = np.median(np.diff(targets["time_s"].to_numpy()))
    frame = np.floor((timestamps - lag_ms - t_onset) / 1000 / frame_s + 1e-9).astype(int)
    return frame, (frame >= 0) & (frame < len(targets))


def targets_at(timestamps, targets: pd.DataFrame, t_onset: float, lag_ms: float = 0.0) -> np.ndarray:
    """
    Target position (deg) on screen at each EyeLink timestamp (ms).

    Frame k (time_s) is on screen from t_onset + time_s until the next frame.
    lag_ms > 0 returns where the target was lag_ms earlier (gaze lagging the target).
    Outside the video and during free viewing: NaN.

    Returns (N, 2) array [x_deg, y_deg].
    """
    frame, inside = _frame_index(timestamps, targets, t_onset, lag_ms)
    xy = np.full((len(frame), 2), np.nan)
    xy[inside] = targets[["x_deg", "y_deg"]].to_numpy()[frame[inside]]
    return xy


def estimate_lag(timestamps, gaze_xy, targets: pd.DataFrame, t_onset: float,
                 max_lag_ms: float = 600, step_ms: float = 4, decimate: int = 4) -> tuple[float, float]:
    """
    Lag (ms) maximising the correlation between gaze and target position.

    The lag = timing error + oculomotor latency (saccades to unpredictable target
    jumps: ~150-250 ms). It is not a pure timing error.
    Correlation (mean of x and y) ignores constant offsets and gain errors in the gaze.

    Returns (lag_ms, r) at the peak.
    """
    t = np.asarray(timestamps, dtype=float)[::decimate]
    g = np.asarray(gaze_xy, dtype=float)[::decimate]
    lags = np.arange(-max_lag_ms, max_lag_ms + step_ms, step_ms)
    r = np.full(len(lags), np.nan)

    for i, lag in enumerate(lags):
        tg = targets_at(t, targets, t_onset, lag)
        ok = ~np.isnan(tg).any(axis=1) & ~np.isnan(g).any(axis=1)
        if ok.sum() < 100:
            continue
        r[i] = np.mean([np.corrcoef(g[ok, k], tg[ok, k])[0, 1] for k in (0, 1)])

    if np.all(np.isnan(r)):
        raise ValueError("estimate_lag: no overlap between valid gaze and targets")
    best = np.nanargmax(r)
    if best in (0, len(lags) - 1):
        warnings.warn(f"Lag at the search edge ({lags[best]:+.0f} ms): increase max_lag_ms or check alignment")
    return float(lags[best]), float(r[best])


# ---- fixation periods for drift correction ---------------------------------------------
def fixation_mask(timestamps, targets: pd.DataFrame, t_onset: float, center_type: str,
                  exclude_after_onset_ms: float = 400) -> np.ndarray:
    """
    True for samples inside centre-fixation periods (target_type == center_type), minus the
    first exclude_after_onset_ms of each period (eye still landing: saccade latency +
    saccade). Periods are runs of consecutive frames with the same target_type.

    Raises if center_type is not in the targets or its targets are not at (0, 0).
    Use with preprocessing.drift_correct(..., mask=fixation_mask(...), reference=0).
    """
    if "target_type" not in targets:
        raise ValueError("targets has no 'target_type' column: regenerate it with recover_target_positions.py")
    is_center = targets["target_type"] == center_type
    if not is_center.any():
        raise ValueError(f"target type {center_type!r} not in targets ({sorted(targets['target_type'].dropna().unique())})")
    off_center = targets.loc[is_center, ["x_deg", "y_deg"]].abs().max().max()
    if not off_center < 1e-6:
        raise ValueError(f"targets of type {center_type!r} are not at the centre (up to {off_center:.2f} deg away)")
    target_types = [center_type]

    types = targets["target_type"].to_numpy()
    starts = np.flatnonzero(np.r_[True, types[1:] != types[:-1]])
    ends = np.r_[starts[1:], len(types)]
    time_s = targets["time_s"].to_numpy()
    frame_s = np.median(np.diff(time_s))

    onsets, durations = [], []
    for a, b in zip(starts, ends):
        if types[a] in target_types:
            on = t_onset + time_s[a] * 1000 + exclude_after_onset_ms
            off = t_onset + (time_s[b - 1] + frame_s) * 1000
            if off > on:
                onsets.append(on)
                durations.append(off - on)
    return make_mask(timestamps, onsets, durations)


# ---- one run ---------------------------------------------------------------------------
def align_run(gaze: pd.DataFrame, physioevents: pd.DataFrame, targets: pd.DataFrame, tr: float,
              n_dummy_tr: int, run_start_message: str, video_onset_message: str,
              lag_range_ms: tuple = (50, 400)) -> tuple[pd.DataFrame, dict]:
    """
    Put gaze and target positions on one time axis.

    gaze : DataFrame with timestamp (EyeLink ms), x_coordinate, y_coordinate in deg (after to_dva)
    targets : *_targets.tsv from recover_target_positions (time_s, x_deg, y_deg, task)

    Returns
    -------
    aligned : gaze + columns time_video_s, volume (fMRI volume index from run start),
              target_x_deg, target_y_deg (no lag applied), target_type (if in targets)
    info : t_start, t_onset (ms), onset_deviation_ms, lag_ms, lag_r, onset_volume
    """
    t_start = find_message(physioevents, run_start_message)
    t_onset = find_message(physioevents, video_onset_message)
    deviation = check_onset(t_start, t_onset, tr, n_dummy_tr)

    ts = gaze["timestamp"].to_numpy(dtype=float)
    xy = gaze[["x_coordinate", "y_coordinate"]].to_numpy(dtype=float)
    lag, r = estimate_lag(ts, xy, targets, t_onset)
    if not lag_range_ms[0] <= lag <= lag_range_ms[1]:
        warnings.warn(f"Gaze-target lag {lag:+.0f} ms outside the expected {lag_range_ms} ms (r = {r:.2f})")

    aligned = gaze.copy()
    aligned["time_video_s"] = (ts - t_onset) / 1000
    aligned["volume"] = np.floor((ts - t_start) / 1000 / tr).astype(int)
    tg = targets_at(ts, targets, t_onset)
    aligned["target_x_deg"], aligned["target_y_deg"] = tg[:, 0], tg[:, 1]
    if "target_type" in targets:
        frame, inside = _frame_index(ts, targets, t_onset)
        aligned["target_type"] = pd.Series(pd.NA, index=aligned.index, dtype="string")
        aligned.loc[inside, "target_type"] = targets["target_type"].to_numpy()[frame[inside]]

    info = {
        "t_start": t_start,
        "t_onset": t_onset,
        "onset_deviation_ms": deviation,
        "lag_ms": lag,
        "lag_r": r,
        "onset_volume": n_dummy_tr,
    }
    return aligned, info
