# baseline xgboost yang lebih adil: threshold tuning ke balanced accuracy
# dan balancing penuh untuk odir tanpa keyword, keduanya resumable
#
# 06_threshold_matched -> results/thr/ (mmist, upenn, odir binary tanpa keyword)
#   xgb_f1_thr       xgboost tanpa balancing, threshold memaksimalkan f1 macro
#   xgb_bacc_thr     xgboost tanpa balancing, threshold memaksimalkan balanced accuracy
#   xgb_cw_bacc_thr  xgboost class weight, threshold memaksimalkan balanced accuracy
# graph_bacc_thr   proposed graph class weight, threshold memaksimalkan balanced
# accuracy
# 05_imbalance_lite -> results/nokw/ (odir binary): i0, i1, i3, i4, i6
#
# jalankan dari root repo (macOS: dua env var wajib):
#     export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#     .venv/bin/python scripts/run_threshold_matched.py
#     MESGRAPH_QUICK=1 .venv/bin/python scripts/run_threshold_matched.py   # smoke test

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

config.USE_ODIR_KEYWORDS = False  # harus di-set sebelum mesgraph.data diimport

import numpy as np  # noqa: E402
from imblearn.over_sampling import RandomOverSampler  # noqa: E402
from imblearn.under_sampling import RandomUnderSampler  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

from mesgraph.data import load_task  # noqa: E402
from mesgraph.experiment import run_experiment  # noqa: E402
from mesgraph.pipelines import early_fusion, proposed_graph  # noqa: E402
from mesgraph.splits import stratify_key  # noqa: E402

TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]
assert (
    "keywords" not in load_task("odir-5k-binary").modality_names
), "keywords masih ada"
SUB = "quick" if config.QUICK else ""


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tune_bacc(y_val, p_val, grid=np.linspace(0.05, 0.95, 91)):
    # threshold yang memaksimalkan balanced accuracy pada validation, seri -> titik
    # tengah
    scores = np.array(
        [balanced_accuracy_score(y_val, (p_val >= t).astype(int)) for t in grid]
    )
    best = np.flatnonzero(scores >= scores.max() - 1e-12)
    return float(grid[best[len(best) // 2]])


def with_bacc_threshold(inner):
    def method(ctx):
        out = inner(ctx)
        out["threshold"] = tune_bacc(
            ctx.y[ctx.val_idx], np.asarray(out["prob"])[ctx.val_idx]
        )
        return out

    return method


def resample_key(y_rows):
    return stratify_key(y_rows, min_count=10)


def random_oversampling(ctx, ff, y, fit_idx):
    idx, _ = RandomOverSampler(random_state=ctx.seed).fit_resample(
        fit_idx.reshape(-1, 1), resample_key(y[fit_idx])
    )
    return ff, y, fit_idx, idx.ravel()


def random_undersampling(ctx, ff, y, fit_idx):
    idx, _ = RandomUnderSampler(random_state=ctx.seed).fit_resample(
        fit_idx.reshape(-1, 1), resample_key(y[fit_idx])
    )
    return ff, y, fit_idx, idx.ravel()


def threshold_methods(data):
    return {
        "xgb_f1_thr": early_fusion("xgb", imbalance="none", tune=True),
        "xgb_bacc_thr": with_bacc_threshold(early_fusion("xgb", imbalance="none")),
        "xgb_cw_bacc_thr": with_bacc_threshold(
            early_fusion("xgb", imbalance="class_weight")
        ),
        "graph_bacc_thr": with_bacc_threshold(proposed_graph(imbalance="class_weight")),
    }


def imbalance_lite_methods(data):
    return {
        "xgb_i0_none": early_fusion("xgb", imbalance="none"),
        "xgb_i1_oversampling": early_fusion(
            "xgb", imbalance="none", prepare=random_oversampling
        ),
        "xgb_i3_undersampling": early_fusion(
            "xgb", imbalance="none", prepare=random_undersampling
        ),
        "xgb_i4_class_weight": early_fusion("xgb", imbalance="class_weight"),
        "xgb_i6_threshold": early_fusion("xgb", imbalance="none", tune=True),
        "graph_i0_none": proposed_graph(imbalance="none"),
        "graph_i1_oversampling": proposed_graph(
            imbalance="none", prepare=random_oversampling
        ),
        "graph_i3_undersampling": proposed_graph(
            imbalance="none", prepare=random_undersampling
        ),
        "graph_i4_class_weight": proposed_graph(imbalance="class_weight"),
        "graph_i6_threshold": proposed_graph(imbalance="none", tune=True),
    }


def step(name, outdir, fn, tasks):
    config.RESULTS_DIR = ROOT / outdir / SUB
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp(f"START {name} -> {config.RESULTS_DIR}")
    t = time.time()
    run_experiment(name, fn, tasks=tasks)
    stamp(f"DONE  {name} in {(time.time() - t) / 60:.1f} min")


step("06_threshold_matched", "results/thr", threshold_methods, TASKS)
step("05_imbalance_lite", "results/nokw", imbalance_lite_methods, ["odir-5k-binary"])
stamp("ALL DONE")
