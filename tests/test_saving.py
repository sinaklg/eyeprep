import json

import numpy as np
import pandas as pd
import pytest
from bids import BIDSLayout

from eyeprep.loading import collect_physio, load_physio
from eyeprep.saving import preproc_path, write_dataset_description
from eyeprep.workflow import preprocess_subject
from test_align import _events
from test_workflow import SETTINGS, _run

SUB, SES, TASK = "01", "01", "DME"
STEM = f"sub-{SUB}_ses-{SES}_task-{TASK}_run-01_recording-eye1"


def _write_settings(path, settings):
    entries = {k: {"description": k, "value": v} for k, v in settings.items()}
    path.write_text("\n".join(f"{k}:\n  description: {json.dumps(e['description'])}\n"
                              f"  value: {json.dumps(e['value'])}" for k, e in entries.items()))


@pytest.fixture
def dataset(tmp_path):
    """Raw BIDS dataset with one simulated DME run, a center settings.yml and the targets file."""
    main = tmp_path / "bids"
    func = main / f"sub-{SUB}" / f"ses-{SES}" / "func"
    func.mkdir(parents=True)
    (main / "dataset_description.json").write_text(json.dumps({"Name": "sim", "BIDSVersion": "1.10.0"}))

    gaze, meta, tg, _ = _run()
    gaze.to_csv(func / f"{STEM}_physio.tsv.gz", sep="\t", header=False, index=False, na_rep="n/a")
    (func / f"{STEM}_physio.json").write_text(json.dumps(
        {"Columns": list(gaze.columns), "SamplingFrequency": 1000, "RecordedEye": "left", **meta["sidecar"]}))
    ev = _events()
    ev.to_csv(func / f"{STEM}_physioevents.tsv.gz", sep="\t", header=False, index=False, na_rep="n/a")
    (func / f"{STEM}_physioevents.json").write_text(json.dumps({"Columns": list(ev.columns)}))

    targets_dir = main / "derivatives" / "eyeprep" / "targets"
    targets_dir.mkdir(parents=True)
    tg.to_csv(targets_dir / "calibration_exp_SIM_1_63_targets.tsv", sep="\t", index=False, na_rep="n/a")

    settings = tmp_path / "code" / "settings.yml"
    settings.parent.mkdir()
    _write_settings(settings, {**SETTINGS, "calibration_task": TASK, "video_name": "calibration_exp_SIM_1_63",
                               "eyetracking_task_names": [TASK, "rest"], "center_code": "SIM"})
    return main, settings


def test_preproc_path(tmp_path):
    raw = tmp_path / "sub-01" / "ses-01" / "func" / f"{STEM}_physio.tsv.gz"
    assert preproc_path(raw, tmp_path) == (tmp_path / "derivatives" / "eyeprep" / "sub-01" / "ses-01" / "func"
                                           / f"{STEM}_desc-preproc_physio.tsv.gz")
    with pytest.raises(ValueError):
        preproc_path(raw.with_name(f"{STEM}_physioevents.tsv.gz"), tmp_path)


def test_dataset_description(tmp_path):
    desc = json.loads(write_dataset_description(tmp_path).read_text())
    assert desc["DatasetType"] == "derivative" and desc["GeneratedBy"][0]["Name"] == "eyeprep"


def test_preprocess_subject_writes_bids_derivatives(dataset, capsys):
    main, settings = dataset
    results = preprocess_subject(main, "sub-01", settings)
    assert "task rest: skipped" in capsys.readouterr().out
    assert len(results) == 1

    # pybids finds the output as a derivative
    layout = BIDSLayout(str(main), validate=False, derivatives=True)
    files = layout.get(subject=SUB, task=TASK, desc="preproc", suffix="physio", extension=".tsv.gz",
                       return_type="filename")
    assert [str(results[0]["tsv"])] == files

    # it reads back with the same loader as raw data, columns from the sidecar
    out, meta = load_physio(files[0])
    assert list(out.columns) == ["timestamp", "x_coordinate", "y_coordinate", "pupil_size", "blink",
                                 "volume", "target_x_deg", "target_y_deg"]
    assert meta["SamplingFrequency"] == pytest.approx(10 / SETTINGS["tr"])
    assert meta["sidecar"]["StartTime"] == pytest.approx((out.timestamp.iloc[0] - 1_000_000) / 1000)
    assert meta["sidecar"]["Sources"] == [f"bids:raw:sub-{SUB}/ses-{SES}/func/{STEM}_physio.tsv.gz"]
    assert meta["sidecar"]["ProcessingSettings"]["drift_corr_center_type"] == "iti"
    assert abs(meta["sidecar"]["QualityMetrics"]["lag_ms"] - 200) <= 4
    assert not out[["x_coordinate", "y_coordinate"]].isna().any().any()

    # the raw collection is not confused by the derivatives
    assert len(collect_physio(BIDSLayout(str(main), validate=False), SUB, task=TASK)) == 1


def test_preprocess_subject_needs_targets(dataset):
    main, settings = dataset
    (main / "derivatives" / "eyeprep" / "targets" / "calibration_exp_SIM_1_63_targets.tsv").unlink()
    with pytest.raises(FileNotFoundError, match="recover_target_positions"):
        preprocess_subject(main, "01", settings)
