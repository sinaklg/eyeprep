"""Preprocess one eye-tracking run: the order of steps and the checks between them."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .align import align_run, fixation_mask, targets_at
from .preprocessing import (
    downsample, drift_correct, gaussian_smooth, interpolate, normalize_pupil, remove_blinks, to_dva,
)

# Settings each center must provide (center settings.yml)
REQUIRED = ["center", "ppd", "tr", "run_start_message", "video_onset_message", "n_dummy_tr"]

# Processing choices, used when a center does not set them
DEFAULTS = {
    "blinks_remove": "pupil_off",                 # 'pupil_off' | 'pupil_off_smooth'
    "drift_corr": "linear",                       # 'linear' | 'median' | None
    "drift_corr_center_type": None,               # trial_type name of centre fixation; None = no drift correction
    "drift_corr_exclude_after_onset_ms": 400,
    "smoothing": "gaussian",                      # 'gaussian' | None
    "sigma": 20,                                  # ms
    "downsampling": None,                         # None | {"samples_per_tr": 10} | {"rate_hz": 100}
}

GAZE = ["x_coordinate", "y_coordinate"]
COLUMNS = ["timestamp", "x_coordinate", "y_coordinate", "pupil_size"]


def _settings(settings: dict) -> dict:
    missing = [k for k in REQUIRED if settings.get(k) is None]
    if missing:
        raise ValueError(f"Missing settings: {missing}")
    return {**DEFAULTS, **{k: v for k, v in settings.items() if v is not None or k in DEFAULTS}}


def _check_calibration_center(meta: dict, center, tol_px: float = 1.0) -> float | None:
    """Distance (px) between the settings' screen centre and the centre of EyeLink's calibration grid."""
    positions = meta.get("sidecar", {}).get("CalibrationPosition")
    if not positions:
        return None
    grid_center = np.median(np.asarray(positions, dtype=float), axis=0)
    dist = float(np.hypot(*(grid_center - np.asarray(center, dtype=float))))
    if dist > tol_px:
        warnings.warn(f"Calibration grid centre {grid_center.tolist()} != settings center {list(center)}: "
                      f"check the screen resolution in the settings")
    return dist


def _target_rate(downsampling: dict, tr: float) -> float:
    if "samples_per_tr" in downsampling:
        return downsampling["samples_per_tr"] / tr
    if "rate_hz" in downsampling:
        return float(downsampling["rate_hz"])
    raise ValueError(f"downsampling must have 'samples_per_tr' or 'rate_hz', got {downsampling}")


def preprocess_run(gaze: pd.DataFrame, meta: dict, physioevents: pd.DataFrame,
                   targets: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, dict]:
    """
    Preprocess one run.

    gaze, meta : from loading.load_physio (pixels, EyeLink ms)
    physioevents : from loading.load_physio(..., physioevents file)
    targets : *_targets.tsv from recover_target_positions
    settings : center settings values (see REQUIRED / DEFAULTS)

    Steps: remove_blinks -> to_dva -> align -> drift_correct -> interpolate -> gaussian_smooth
           -> normalize_pupil -> downsample
    Drift is fitted before interpolation, so blink samples stay out of the fit.

    Returns
    -------
    out : timestamp, x/y in deg, pupil (normalised), time_video_s, volume,
          target_x_deg, target_y_deg, trial_type, blink (True where interpolated, before downsampling)
    info : what was done and checked
    """
    cfg = _settings(settings)
    fs = meta["SamplingFrequency"]
    info = {"file": meta.get("file"), "sampling_rate": fs, "n_samples": len(gaze)}

    samples = gaze[COLUMNS].to_numpy(dtype=float)
    steps = np.diff(samples[:, 0])
    info["n_gaps"] = int((steps > 1.5 * 1000 / fs).sum())
    if info["n_gaps"]:
        warnings.warn(f"{info['n_gaps']} gaps in the recording (longest {steps.max():.0f} ms)")
    info["calibration_center_offset_px"] = _check_calibration_center(meta, cfg["center"])

    # 1. blinks -> NaN, 2. pixels -> deg
    samples = remove_blinks(samples, cfg["blinks_remove"], fs)
    blink = np.isnan(samples[:, 1])
    info["blink_fraction"] = float(blink.mean())
    samples = to_dva(samples, cfg["center"], cfg["ppd"])
    df = pd.DataFrame(samples, columns=COLUMNS)

    # 3. align with the video targets
    df, align_info = align_run(df, physioevents, targets, cfg["tr"], cfg["n_dummy_tr"],
                               cfg["run_start_message"], cfg["video_onset_message"])
    info.update(align_info)

    # 4. drift (centre fixation only, before interpolation)
    center_type = cfg["drift_corr_center_type"]
    if cfg["drift_corr"] is None or center_type is None:
        reason = "drift_corr is None" if cfg["drift_corr"] is None else "no drift_corr_center_type in settings"
        print(f"[eyeprep] drift correction skipped: {reason}")
        info["drift_corr"] = None
    else:
        mask = fixation_mask(df.timestamp, targets, info["t_onset"], center_type,
                             cfg["drift_corr_exclude_after_onset_ms"])
        ts = df.timestamp.to_numpy()
        for col, axis in zip(GAZE, "xy"):
            before = df[col].to_numpy()
            df[col] = drift_correct(before, cfg["drift_corr"], mask, 0.0, timestamps=ts)
            removed = before - df[col].to_numpy()          # the fitted trend (constant for 'median')
            ok = ~np.isnan(removed)
            info[f"drift_{axis}_deg_per_min"] = float(np.polyfit(ts[ok] / 60_000, removed[ok], 1)[0])
            info[f"drift_{axis}_offset_deg"] = float(np.median(removed[ok]))
        residual = np.hypot(df.loc[mask, GAZE[0]], df.loc[mask, GAZE[1]])
        info.update(drift_corr=cfg["drift_corr"], drift_fit_s=float(mask.sum() / fs),
                    center_fixation_error_deg=float(np.nanmedian(residual)))

    # 5. interpolate blinks, 6. smooth, 7. pupil
    for col in GAZE + ["pupil_size"]:
        df[col] = interpolate(df[col].to_numpy())
    if cfg["smoothing"] == "gaussian":
        for col in GAZE:
            df[col] = gaussian_smooth(df[col].to_numpy(), fs, sigma_ms=cfg["sigma"])
    elif cfg["smoothing"] is not None:
        raise ValueError(f"Unknown smoothing: {cfg['smoothing']!r} (only 'gaussian' or None)")
    df["pupil_size"] = normalize_pupil(df["pupil_size"].to_numpy())
    df["blink"] = blink

    # 8. downsample, then rebuild the time-based columns on the new timestamps
    if cfg["downsampling"]:
        rate = _target_rate(cfg["downsampling"], cfg["tr"])
        ds = pd.DataFrame(downsample(df[COLUMNS].to_numpy(), fs, rate), columns=COLUMNS)
        ts = ds.timestamp.to_numpy()
        ds["time_video_s"] = (ts - info["t_onset"]) / 1000
        ds["volume"] = np.floor((ts - info["t_start"]) / 1000 / cfg["tr"]).astype(int)
        tg = targets_at(ts, targets, info["t_onset"])
        ds["target_x_deg"], ds["target_y_deg"] = tg[:, 0], tg[:, 1]
        if "trial_type" in df:
            ds["trial_type"] = df["trial_type"].to_numpy()[
                np.clip(np.searchsorted(df.timestamp.to_numpy(), ts, side="right") - 1, 0, len(df) - 1)]
        # fraction of blink samples in each output bin
        bins = np.searchsorted(ts, df.timestamp.to_numpy(), side="right") - 1
        ds["blink"] = np.bincount(bins.clip(0), weights=blink, minlength=len(ds))[:len(ds)] / \
            np.maximum(np.bincount(bins.clip(0), minlength=len(ds))[:len(ds)], 1)
        df = ds
        info["output_rate_hz"] = rate
    else:
        info["output_rate_hz"] = fs

    return df, info


# ---- subject level -----------------------------------------------------------------------
def load_settings(settings_file) -> dict:
    """'value' entries of a center settings.yml (description / value format)."""
    import yaml

    with open(settings_file) as f:
        entries = yaml.safe_load(f) or {}
    return {key: entry["value"] for key, entry in entries.items()}


def _video_name(settings: dict) -> str:
    if settings.get("video_name"):
        return settings["video_name"]
    return f"calibration_exp_{settings['center_code']}_{settings['tr']:g}".replace(".", "_")


def preprocess_subject(main_dir, subject: str, settings_file, layout=None) -> list[dict]:
    """
    Preprocess and save every calibration-task run of a subject (all sessions).

    Reads targets from derivatives/eyeprep/targets/{video_name}_targets.tsv
    (recover_target_positions.py) and writes derivatives/eyeprep/sub-*/[ses-*/]func/
    *_desc-preproc_physio.tsv.gz + .json.

    Returns one dict per run: raw file, output files, info.
    """
    from bids import BIDSLayout

    from .loading import collect_physio, load_physio
    from .saving import derivatives_dir, save_preproc, write_dataset_description

    main_dir = Path(main_dir)
    settings = load_settings(settings_file)
    task = settings.get("calibration_task")
    if not task:
        raise ValueError(f"No calibration_task in {settings_file}")
    for other in set(settings.get("eyetracking_task_names") or []) - {task}:
        print(f"[eyeprep] task {other}: skipped, only the calibration task ({task}) can be preprocessed so far")

    targets_file = derivatives_dir(main_dir) / "targets" / f"{_video_name(settings)}_targets.tsv"
    if not targets_file.exists():
        raise FileNotFoundError(f"{targets_file} not found: run recover_target_positions.py first")
    targets = pd.read_csv(targets_file, sep="\t", na_values="n/a")

    write_dataset_description(main_dir)
    layout = layout or BIDSLayout(str(main_dir), validate=False)
    physio_files = collect_physio(layout, subject, task=task)
    if not physio_files:
        raise FileNotFoundError(f"No {task} physio files for {subject} in {main_dir}")

    results = []
    for physio_file in physio_files:
        events_file = physio_file.replace("_physio.tsv.gz", "_physioevents.tsv.gz")
        gaze, meta = load_physio(physio_file, layout)
        events, _ = load_physio(events_file, layout)
        print(f"[eyeprep] {Path(physio_file).name}")
        out, info = preprocess_run(gaze, meta, events, targets, settings)
        tsv, sidecar = save_preproc(out, info, _settings(settings), physio_file, main_dir)
        print(f"[eyeprep]   -> {tsv.relative_to(main_dir)}  (lag {info['lag_ms']:.0f} ms, "
              f"blinks {info['blink_fraction']:.1%})")
        results.append({"raw": physio_file, "tsv": tsv, "json": sidecar, "info": info})
    return results
