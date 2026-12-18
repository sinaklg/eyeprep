"""Write preprocessed runs as a BIDS derivatives dataset: {main_dir}/derivatives/eyeprep/."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__

PIPELINE = "eyeprep"
BIDS_VERSION = "1.10.0"

# Columns of the preprocessed physio file, with their BIDS column descriptions
OUTPUT_COLUMNS = {
    "timestamp": {"LongName": "Timestamp", "Description": "Eye-tracker clock time of the sample", "Units": "ms"},
    "x_coordinate": {"LongName": "Gaze position (x)",
                     "Description": "Horizontal gaze position relative to screen centre, right = positive",
                     "Units": "deg"},
    "y_coordinate": {"LongName": "Gaze position (y)",
                     "Description": "Vertical gaze position relative to screen centre, up = positive",
                     "Units": "deg"},
    "pupil_size": {"LongName": "Pupil size", "Description": "Pupil size, min-max normalised to [-1, 1] within the run",
                   "Units": "arbitrary"},
    "blink": {"LongName": "Blink", "Description": "Fraction of the samples in this output sample that were blinks "
                                                  "(removed and interpolated); 0 or 1 without downsampling",
              "Units": "fraction"},
    "volume": {"LongName": "fMRI volume", "Description": "Index of the fMRI volume (TR) the sample falls in, "
                                                         "counted from the run start message (volume 0)"},
    "target_x_deg": {"LongName": "Target position (x)",
                     "Description": "Calibration target position on screen (n/a: no target)", "Units": "deg"},
    "target_y_deg": {"LongName": "Target position (y)",
                     "Description": "Calibration target position on screen (n/a: no target)", "Units": "deg"},
}

STEPS = ("blink removal -> pixels to deg -> alignment with the calibration video -> drift correction "
         "(centre-fixation periods) -> interpolation -> Gaussian smoothing -> pupil normalisation -> downsampling")


def derivatives_dir(main_dir) -> Path:
    return Path(main_dir) / "derivatives" / PIPELINE


def write_dataset_description(main_dir) -> Path:
    """{main_dir}/derivatives/eyeprep/dataset_description.json (GeneratedBy is required for derivatives)."""
    out_dir = derivatives_dir(main_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "dataset_description.json"
    description = {
        "Name": "eyeprep: preprocessed eye-tracking data",
        "BIDSVersion": BIDS_VERSION,
        "DatasetType": "derivative",
        "GeneratedBy": [{"Name": PIPELINE, "Version": __version__,
                         "CodeURL": "https://github.com/sinaklg/eyeprep"}],
        "DatasetLinks": {"raw": "../../"},
    }
    path.write_text(json.dumps(description, indent=2))
    return path


def preproc_path(raw_tsv, main_dir) -> Path:
    """Raw *_physio.tsv.gz -> same relative path under derivatives/eyeprep, with desc-preproc."""
    raw_tsv, main_dir = Path(raw_tsv).resolve(), Path(main_dir).resolve()
    if not raw_tsv.name.endswith("_physio.tsv.gz"):
        raise ValueError(f"Not a physio file: {raw_tsv.name}")
    name = raw_tsv.name.replace("_physio.tsv.gz", "_desc-preproc_physio.tsv.gz")
    return derivatives_dir(main_dir) / raw_tsv.parent.relative_to(main_dir) / name


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_preproc(out: pd.DataFrame, info: dict, settings: dict, raw_tsv, main_dir) -> tuple[Path, Path]:
    """
    Write a preprocessed run (BIDS physio: no header, Columns in the sidecar) and its sidecar
    with the processing settings and the checks from preprocess_run.

    Returns (tsv_path, json_path).
    """
    tsv = preproc_path(raw_tsv, main_dir)
    tsv.parent.mkdir(parents=True, exist_ok=True)
    columns = [c for c in OUTPUT_COLUMNS if c in out]
    out[columns].to_csv(tsv, sep="\t", header=False, index=False, na_rep="n/a", compression="gzip")

    raw_rel = Path(raw_tsv).resolve().relative_to(Path(main_dir).resolve()).as_posix()
    sidecar = {
        "Columns": columns,
        **{c: OUTPUT_COLUMNS[c] for c in columns},
        "SamplingFrequency": info["output_rate_hz"],
        "StartTime": (float(out["timestamp"].iloc[0]) - info["t_start"]) / 1000,
        "Sources": [f"bids:raw:{raw_rel}"],
        "Description": STEPS,
        "ProcessingSettings": _jsonable(settings),
        "QualityMetrics": _jsonable(info),
    }
    json_path = tsv.with_name(tsv.name.replace(".tsv.gz", ".json"))
    json_path.write_text(json.dumps(sidecar, indent=2))
    return tsv, json_path
