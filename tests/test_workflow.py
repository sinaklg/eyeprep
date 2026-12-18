import numpy as np
import pandas as pd
import pytest

from eyeprep.align import targets_at
from eyeprep.workflow import preprocess_run
from test_align import T_ONSET, TR, N_DUMMY, _events, _targets_iti

FS, PPD, CENTER = 1000, 57.78, (960.0, 540.0)
LAG_MS, DRIFT_DEG = 200, 1.0
SETTINGS = {
    "center": list(CENTER), "ppd": PPD, "tr": TR, "n_dummy_tr": N_DUMMY,
    "run_start_message": "Go_Rest_Video", "video_onset_message": "Video",
    "drift_corr_center_type": "iti", "downsampling": {"samples_per_tr": 10},
}


def _run(seed=0):
    """Raw EyeLink-like run in pixels: gaze follows targets with a lag, linear x drift, blinks."""
    rng = np.random.default_rng(seed)
    tg = _targets_iti()
    ts = np.arange(T_ONSET - N_DUMMY * TR * 1000, T_ONSET + tg.time_s.iloc[-1] * 1000 + 3000)
    deg = targets_at(ts - LAG_MS, tg, T_ONSET)
    deg = np.where(np.isnan(deg), 0.0, deg) + rng.normal(0, 0.05, deg.shape)
    deg[:, 0] += DRIFT_DEG * (ts - ts[0]) / (ts[-1] - ts[0])
    x, y = CENTER[0] + deg[:, 0] * PPD, CENTER[1] - deg[:, 1] * PPD
    pupil = 4000 + rng.normal(0, 50, len(ts))
    blink = np.zeros(len(ts), bool)
    for start in rng.choice(len(ts) - 200, 20, replace=False):
        blink[start:start + 150] = True
    x[blink], y[blink], pupil[blink] = np.nan, np.nan, 0.0
    gaze = pd.DataFrame({"timestamp": ts, "x_coordinate": x, "y_coordinate": y, "pupil_size": pupil})
    meta = {"SamplingFrequency": FS, "file": "sim",
            "sidecar": {"CalibrationPosition": [[960, 540], [960, 348], [960, 732], [576, 540], [1344, 540]]}}
    return gaze, meta, tg, blink


def test_preprocess_run_end_to_end():
    gaze, meta, tg, blink = _run()
    out, info = preprocess_run(gaze, meta, _events(), tg, SETTINGS)

    # downsampled to 10 samples per TR, no NaN left in gaze or pupil
    assert info["output_rate_hz"] == pytest.approx(10 / TR)
    assert np.median(np.diff(out.timestamp)) == pytest.approx(TR * 100)
    assert not out[["x_coordinate", "y_coordinate", "pupil_size"]].isna().any().any()
    assert out.pupil_size.between(-1, 1).all()

    # checks reported
    assert info["calibration_center_offset_px"] == 0
    assert info["n_gaps"] == 0
    assert info["blink_fraction"] > blink.mean()               # blinks extended by +-150 ms
    assert abs(info["lag_ms"] - LAG_MS) <= 4
    minutes = (gaze.timestamp.iloc[-1] - gaze.timestamp.iloc[0]) / 60_000
    assert info["drift_x_deg_per_min"] == pytest.approx(DRIFT_DEG / minutes, rel=0.05)
    assert abs(info["drift_y_deg_per_min"]) < 0.02
    assert info["center_fixation_error_deg"] < 0.1

    # drift removed: gaze matches the lagged target in the middle of each fixation trial
    tt = targets_at(out.timestamp - LAG_MS, tg, T_ONSET)
    stable = (out.trial_type == "fixation") & (out.blink == 0)
    stable &= np.r_[False, (np.diff(tt[:, 0]) == 0) & (np.diff(tt[:, 1]) == 0)]   # not at a jump
    err = np.hypot(out.x_coordinate - tt[:, 0], out.y_coordinate - tt[:, 1])[stable]
    assert np.median(err) < 0.15

    # volume of the video onset = number of dummies
    assert out.loc[out.time_video_s >= 0, "volume"].iloc[0] == N_DUMMY


def test_preprocess_run_no_downsampling_keeps_rate():
    gaze, meta, tg, _ = _run()
    out, info = preprocess_run(gaze, meta, _events(), tg, {**SETTINGS, "downsampling": None})
    assert len(out) == len(gaze) and info["output_rate_hz"] == FS
    assert out.blink.dtype == bool


def test_preprocess_run_skips_drift_without_center_type(capsys):
    gaze, meta, tg, _ = _run()
    _, info = preprocess_run(gaze, meta, _events(), tg, {**SETTINGS, "drift_corr_center_type": None})
    assert "drift correction skipped: no drift_corr_center_type" in capsys.readouterr().out
    assert info["drift_corr"] is None and "drift_x_deg_per_min" not in info


def test_preprocess_run_missing_settings():
    gaze, meta, tg, _ = _run()
    with pytest.raises(ValueError, match="n_dummy_tr"):
        preprocess_run(gaze, meta, _events(), tg, {k: v for k, v in SETTINGS.items() if k != "n_dummy_tr"})


def test_preprocess_run_calibration_center_mismatch_warns():
    gaze, meta, tg, _ = _run()
    with pytest.warns(UserWarning, match="Calibration grid centre"):
        preprocess_run(gaze, meta, _events(), tg, {**SETTINGS, "center": [840.0, 525.0]})
