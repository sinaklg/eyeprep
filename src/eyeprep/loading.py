"""Loading and saving eye-tracking data."""
import json
import re
from pathlib import Path

import pandas as pd

DEEPMREYE_PATTERN = re.compile(
    r"sub-(?P<subject>[^_]+)_ses-(?P<session>[^_]+)_task-(?P<task>.+?)_run-0*(?P<run>\d+)"
    r"_pred_(?P<resolution>median|subtr)\.tsv\.gz$"
)

def convert_deepmreye(tsv_path):
    """
    Read an int_deepmreye prediction file + sidecar into eyeprep's internal format.

    Returns
    -------
    df : DataFrame with columns timestamp (ms), x (deg), y (deg)
    meta : dict with SamplingFrequency, units, source, and BIDS entities parsed from the filename
    """
    tsv_path = Path(tsv_path)
    match = DEEPMREYE_PATTERN.search(tsv_path.name)
    if match is None:
        raise ValueError(f"{tsv_path.name} does not look like an int_deepmreye prediction file")
    if match["session"].startswith("ses-"):
        raise ValueError(f"{tsv_path.name}: doubled session prefix (ses-ses-), rerun int_deepmreye with the fixed filenames")
    json_path = Path(str(tsv_path).replace(".tsv.gz", ".json"))
    if not json_path.exists():
        raise FileNotFoundError(f"Missing sidecar {json_path.name}: run write_deepmreye_sidecar first")
    sidecar = json.loads(json_path.read_text())

    raw = pd.read_csv(tsv_path, sep="\t")
    expected = sidecar["Columns"]
    if list(raw.columns) != expected:
        raise ValueError(f"{tsv_path.name}: columns {list(raw.columns)} do not match sidecar {expected}")

    to_ms = {"s": 1000.0, "ms": 1.0}[sidecar["timestamp"]["Units"]]
    df = pd.DataFrame({
        "timestamp": raw["timestamp"].to_numpy() * to_ms,
        "x": raw["X"].to_numpy(),
        "y": raw["Y"].to_numpy(),
    })
    meta = {
        "source": "deepmreye",
        "SamplingFrequency": sidecar["SamplingFrequency"],
        "units": sidecar["X"]["Units"],
        "has_pupil": False,
        **match.groupdict(),
        "sidecar": sidecar,
    }
    meta["run"] = int(meta["run"])
    return df, meta

# ---- BIDS eye-tracking (eye2bids output) -----------------------------------------------
def collect_physio(layout, subject, task=None, session=None, suffix="physio"):
    """
    Sorted list of eye-tracking files for a subject.

    suffix : 'physio' (samples) or 'physioevents' (messages, fixations, saccades, blinks)
    task, session : None = all
    """
    if suffix not in ("physio", "physioevents"):
        raise ValueError(f"suffix must be 'physio' or 'physioevents', got {suffix!r}")
    query = {"subject": subject.replace("sub-", ""), "suffix": suffix, "extension": ".tsv.gz"}
    if task is not None:
        query["task"] = task
    if session is not None:
        query["session"] = session.replace("ses-", "")
    return sorted(layout.get(return_type="filename", **query))


def load_physio(tsv_path, layout=None):
    """
    Read one physio or physioevents .tsv.gz with its JSON sidecar.

    layout : optional BIDSLayout, to read metadata with BIDS inheritance
             (otherwise the sidecar next to the file is used)

    Returns
    -------
    df : DataFrame with the sidecar's Columns as column names ("n/a" -> NaN)
    meta : dict with SamplingFrequency, RecordedEye, StartTime, BIDS entities, file, sidecar
    """
    from bids.layout import parse_file_entities

    tsv_path = Path(tsv_path)
    if layout is not None:
        sidecar = layout.get_metadata(str(tsv_path))
    else:
        json_path = tsv_path.with_name(tsv_path.name.replace(".tsv.gz", ".json"))
        if not json_path.exists():
            raise FileNotFoundError(f"Missing sidecar {json_path.name}")
        sidecar = json.loads(json_path.read_text())
    if "Columns" not in sidecar:
        raise ValueError(f"{tsv_path.name}: sidecar has no 'Columns' field")

    columns = sidecar["Columns"]
    df = pd.read_csv(tsv_path, sep="\t", header=None, na_values="n/a")
    # never label columns silently: a count mismatch means the sidecar does not describe this file
    if df.shape[1] != len(columns):
        raise ValueError(f"{tsv_path.name}: {df.shape[1]} columns in file, {len(columns)} in sidecar {columns}")
    df.columns = columns

    meta = {
        "SamplingFrequency": sidecar.get("SamplingFrequency"),
        "RecordedEye": sidecar.get("RecordedEye"),
        "StartTime": sidecar.get("StartTime"),
        **parse_file_entities(str(tsv_path)),
        "file": tsv_path.name,
        "sidecar": sidecar,
    }
    return df, meta
