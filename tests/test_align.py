import numpy as np
import pandas as pd
import pytest

from eyeprep.align import find_message, check_onset, targets_at, estimate_lag, align_run

FPS, TR, N_DUMMY = 120, 1.63, 6
T_START = 1_000_000.0                          # EyeLink ms
T_ONSET = T_START + N_DUMMY * TR * 1000


def _targets(seed=0, n_trials=60):
    """Fixation jumps on a 7x3 grid (1 TR each), with a free-viewing block in the middle."""
    rng = np.random.default_rng(seed)
    n_frm = int(round(TR * FPS))
    xs, ys = np.linspace(-11, 11, 7), np.linspace(-6.1875, 6.1875, 3)
    chunks = []
    for k in range(n_trials):
        task = 4 if 30 <= k < 33 else 2
        xy = (np.full((n_frm, 2), np.nan) if task == 4
              else np.tile([rng.choice(xs), rng.choice(ys)], (n_frm, 1)))
        chunks.append(np.column_stack([np.full(n_frm, task), xy]))
    pos = pd.DataFrame(np.vstack(chunks), columns=["task", "x_deg", "y_deg"])
    pos.insert(0, "time_s", np.arange(len(pos)) / FPS)
    return pos


def _gaze(targets, lag_ms, seed=1):
    """1000 Hz gaze following the targets with a lag, offset, gain error, noise and blinks."""
    rng = np.random.default_rng(seed)
    ts = np.arange(T_START - 2000, T_ONSET + targets.time_s.iloc[-1] * 1000 + 2000)
    xy = targets_at(ts, targets, T_ONSET, lag_ms)
    xy = np.where(np.isnan(xy), rng.normal(0, 5, xy.shape), xy)      # free viewing / outside video
    xy = 0.9 * xy + 0.5 + rng.normal(0, 0.3, xy.shape)
    xy[rng.random(len(ts)) < 0.02] = np.nan                           # blinks
    return pd.DataFrame({"timestamp": ts, "x_coordinate": xy[:, 0], "y_coordinate": xy[:, 1]})


def _events(onset=T_ONSET):
    return pd.DataFrame({
        "onset": [T_START - 30_000, T_START, onset, T_START + 300_000],
        "duration": np.nan, "trial_type": np.nan, "blink": np.nan,
        "message": ["START", "Go_Rest_Video", "Video", "END"],
    })


def test_find_message():
    assert find_message(_events(), "Video") == T_ONSET


def test_find_message_missing_lists_messages():
    with pytest.raises(ValueError, match="Go_Rest_Video"):
        find_message(_events(), "Video_Start")


def test_find_message_duplicate():
    ev = pd.concat([_events(), _events()])
    with pytest.raises(ValueError, match="2 times"):
        find_message(ev, "Video")


def test_check_onset():
    assert check_onset(T_START, T_ONSET, TR, N_DUMMY) == pytest.approx(0)
    with pytest.warns(UserWarning, match="expected"):
        check_onset(T_START, T_ONSET + 200, TR, N_DUMMY)


def test_targets_at_frame_boundaries():
    tg = _targets()
    frame_ms = 1000 / FPS
    xy = targets_at([T_ONSET - 1, T_ONSET, T_ONSET + frame_ms - 0.01, T_ONSET + frame_ms], tg, T_ONSET)
    assert np.isnan(xy[0]).all()                                   # before the video
    np.testing.assert_array_equal(xy[1], tg.loc[0, ["x_deg", "y_deg"]])
    np.testing.assert_array_equal(xy[2], tg.loc[0, ["x_deg", "y_deg"]])
    np.testing.assert_array_equal(xy[3], tg.loc[1, ["x_deg", "y_deg"]])


@pytest.mark.parametrize("true_lag", [0, 120, 200, 350])
def test_estimate_lag(true_lag):
    tg = _targets()
    g = _gaze(tg, true_lag)
    lag, r = estimate_lag(g.timestamp, g[["x_coordinate", "y_coordinate"]], tg, T_ONSET)
    assert abs(lag - true_lag) <= 4 and r > 0.9


def test_align_run():
    tg = _targets()
    aligned, info = align_run(_gaze(tg, 200), _events(), tg, TR, N_DUMMY, "Go_Rest_Video", "Video")
    assert info["onset_volume"] == N_DUMMY and abs(info["lag_ms"] - 200) <= 4
    first = aligned.loc[aligned.timestamp >= T_ONSET].iloc[0]
    assert first.volume == N_DUMMY and first.time_video_s == 0
    np.testing.assert_array_equal(first[["target_x_deg", "target_y_deg"]], tg.loc[0, ["x_deg", "y_deg"]])


def test_align_run_warns_on_implausible_lag():
    tg = _targets()
    with pytest.warns(UserWarning, match="outside the expected"):
        align_run(_gaze(tg, 0), _events(), tg, TR, N_DUMMY, "Go_Rest_Video", "Video")


# ---- drift correction from ITI (centre) fixations ------------------------------------------
from eyeprep.align import fixation_mask
from eyeprep.preprocessing import drift_correct, make_mask


def _targets_iti(seed=0):
    """ITI (5 TR, centre) | 20 fixations | ITI | 6 free viewing (3 TR) | ITI, like the calibration video."""
    rng = np.random.default_rng(seed)
    n_tr = int(round(TR * FPS))
    xs, ys = np.linspace(-13.67, 13.67, 7), np.linspace(-7.69, 7.69, 3)
    plan = [("iti", 5)] + [("fixation", 1)] * 20 + [("iti", 5)] + [("freeview", 3)] * 6 + [("iti", 5)]
    rows = []
    for ttype, n in plan:
        xy = {"iti": [0.0, 0.0], "fixation": [rng.choice(xs), rng.choice(ys)], "freeview": [np.nan, np.nan]}[ttype]
        rows += [(ttype, *xy)] * (n * n_tr)
    pos = pd.DataFrame(rows, columns=["target_type", "x_deg", "y_deg"])
    pos.insert(0, "time_s", np.arange(len(pos)) / FPS)
    return pos


def test_fixation_mask_iti_periods():
    tg = _targets_iti()
    ts = np.arange(T_ONSET, T_ONSET + tg.time_s.iloc[-1] * 1000 + 1)
    mask = fixation_mask(ts, tg, T_ONSET, "iti", exclude_after_onset_ms=400)
    iti_ms = (tg.target_type == "iti").sum() / 3 / FPS * 1000          # frame-rounded ITI length
    last_frame_ms = 1000 / FPS                                          # ts stops at the last frame's onset
    expected = 3 * (iti_ms - 400) - last_frame_ms                       # 3 ITIs, 400 ms dropped from each
    assert mask.sum() == pytest.approx(expected, abs=3)
    assert not mask[ts < T_ONSET + 400].any() and mask[ts == T_ONSET + 400].all()
    tt = targets_at(ts[mask], tg, T_ONSET)
    np.testing.assert_array_equal(tt, 0)                                # only centre targets


def test_fixation_mask_errors():
    tg = _targets_iti()
    with pytest.raises(ValueError, match="not in targets"):
        fixation_mask([T_ONSET], tg, T_ONSET, "fixations")
    with pytest.raises(ValueError, match="regenerate"):
        fixation_mask([T_ONSET], tg.drop(columns="target_type"), T_ONSET, "iti")
    with pytest.raises(ValueError, match="not at the centre"):            # grid targets declared as centre
        fixation_mask([T_ONSET], tg, T_ONSET, "fixation")


def test_drift_removed_with_iti_mask():
    """Gaze = target + linear drift (2 deg over the run): ITI mask removes it, a fixation mask does not."""
    tg = _targets_iti()
    ts = np.arange(T_ONSET, T_ONSET + tg.time_s.iloc[-1] * 1000 + 1)
    true = targets_at(ts - 200, tg, T_ONSET)                 # gaze follows with 200 ms latency
    drift = 2.0 * (ts - ts[0]) / (ts[-1] - ts[0])
    x = true[:, 0] + drift

    good = drift_correct(x, "linear", fixation_mask(ts, tg, T_ONSET, "iti"), 0.0, timestamps=ts)
    fix = make_mask(ts, [T_ONSET + 5 * TR * 1000], [20 * TR * 1000])   # fixation block, bypassing the check
    bad = drift_correct(x, "linear", fix, 0.0, timestamps=ts)
    ok = ~np.isnan(true[:, 0])
    assert np.max(np.abs(good[ok] - true[ok, 0])) < 1e-6
    assert np.max(np.abs(bad[ok] - true[ok, 0])) > 0.5


def test_drift_correct_timestamps_with_gap():
    """A recording gap: index-based fit is wrong, timestamp-based fit removes the drift exactly."""
    ts = np.r_[np.arange(0, 10_000), np.arange(60_000, 70_000)].astype(float)   # 50 s gap
    x = 0.001 * ts
    assert np.max(np.abs(drift_correct(x, timestamps=ts))) < 1e-9
    assert np.max(np.abs(drift_correct(x))) > 1


def test_align_run_target_type():
    tg = _targets_iti()
    aligned, _ = align_run(_gaze(tg, 200), _events(), tg, TR, N_DUMMY, "Go_Rest_Video", "Video")
    assert aligned.loc[aligned.timestamp < T_ONSET, "target_type"].isna().all()
    assert aligned.loc[aligned.timestamp == T_ONSET, "target_type"].item() == "iti"
