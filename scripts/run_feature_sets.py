# set fitur: clinical + genomic saja (clingen) dan kolom klinis ke-15 (asal cohort) pada
# MMIST-ccRCC
# base model: xgb, lgbm, cat; tiap base model dijalankan tanpa dan dengan koreksi graph
# kolom ke-15 (source_tcga) adalah asumsi, bukan definisi dari data
#
# jalankan dari root repo:
#     .venv/bin/python scripts/run_feature_sets.py
#     MESGRAPH_QUICK=1 .venv/bin/python scripts/run_feature_sets.py   # smoke test

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

config.RESULTS_DIR = ROOT / "results/features" / ("quick" if config.QUICK else "")

from mesgraph.baselines import graph_correction  # noqa: E402
from mesgraph.experiment import run_experiment  # noqa: E402
from mesgraph.pipelines import early_fusion  # noqa: E402

TASKS = [
    "mmist-ccrcc-clingen",
    "mmist-ccrcc-clingen-src",
    "mmist-ccrcc-src",
    "mmist-ccrcc-clingen-full618",
    "mmist-ccrcc-clingen-src-full618",
    "mmist-ccrcc-src-full618",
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
    run_experiment("07_features", methods, tasks=TASKS)
    print("done")
