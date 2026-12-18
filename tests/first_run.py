from pathlib import Path
import pandas as pd, yaml
from bids import BIDSLayout
from eyeprep.loading import collect_physio, load_physio
from eyeprep.workflow import preprocess_run

main_dir = Path("/Users/sinakling/tmp/For_Sina/FrenchMinds")
code_dir = Path("/Users/sinakling/tmp/For_Sina/FrenchMinds/code/")
subject, session, task = "sub-MAR02R", "ses-S03", "DME"

settings = {k: v["value"] for k, v in yaml.safe_load(open(code_dir / "settings.yml")).items()}
settings.update(run_start_message="Go_Rest_Video", video_onset_message="Video", n_dummy_tr=6,
                downsampling={"samples_per_tr": 10})
targets = pd.read_csv(main_dir / "derivatives/pp_data/eyetracking/timecourses/calibration_exp_INT_1_63_targets.tsv",
                      sep="\t", na_values="n/a")

layout = BIDSLayout(main_dir, validate=False)
gaze, meta = load_physio(collect_physio(layout, subject, task, session)[0], layout)
events, _ = load_physio(collect_physio(layout, subject, task, session, suffix="physioevents")[0], layout)

out, info = preprocess_run(gaze, meta, events, targets, settings)
for k, v in info.items():
    print(f"{k:32s} {v}")
out.to_csv(main_dir / f"{subject}_{session}_task-{task}_run-01_preproc_test.tsv", sep="\t", index=False, na_rep="n/a")