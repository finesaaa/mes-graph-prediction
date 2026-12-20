# ablation embedding Med3D (CT dan MRI resmi MMIST) dan base model pada MMIST-ccRCC
#
# setting fitur: fitur saat ini, + Med3D CT, + Med3D CT dan MRI
# setting label: os12 (label terkoreksi) dan full618 (vital_status_12 bawaan, 618
# pasien)
# base model: xgb, lgbm, cat; tiap base model dijalankan tanpa dan dengan koreksi graph
#
# jalankan dari root repo:
#     .venv/bin/python scripts/run_med3d.py
#     MESGRAPH_QUICK=1 .venv/bin/python scripts/run_med3d.py   # smoke test

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

config.RESULTS_DIR = ROOT / "results/med3d" / ("quick" if config.QUICK else "")

from mesgraph.baselines import graph_correction  # noqa: E402
from mesgraph.experiment import run_experiment  # noqa: E402
from mesgraph.pipelines import early_fusion  # noqa: E402

TASKS = [
    "mmist-ccrcc",
    "mmist-ccrcc-ct",
    "mmist-ccrcc-ct-mri",
    "mmist-ccrcc-full618",
    "mmist-ccrcc-ct-mri-full618",
]
BASES = ["xgb", "lgbm", "cat"]


def methods(data):
    out = {}
    for base in BASES:
        out[f"{base}_class_weight"] = early_fusion(model=base, imbalance="class_weight")
        out[f"{base}_graph_correction"] = graph_correction("hybrid", base=base)
    return out


if __name__ == "__main__":
    print("results dir:", config.RESULTS_DIR)
    run_experiment("05_med3d", methods, tasks=TASKS)
    print("done")
