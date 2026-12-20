# M3Care dan MUSE dari repositori resmi (src/mesgraph/official_baselines.py)
# pada split 3 seed x 5 fold yang sama dengan run_mes_v2.py, sehingga baris berpasangan
# dengan results/v2
#
# jalankan:
#   export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#   .venv/bin/python scripts/run_official_baselines.py
# output: results/official/official_results.csv

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

from mesgraph import config

config.USE_ODIR_KEYWORDS = False  # sebelum mesgraph.data diimport
import os

from mesgraph.baselines import val_threshold
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.official_baselines import m3care_official, muse_official

# MESGRAPH_SEEDS="3,4,5" dan MESGRAPH_OUT memilih seed baru dan folder output terpisah
if os.environ.get("MESGRAPH_SEEDS"):
    config.SEEDS = [int(x) for x in os.environ["MESGRAPH_SEEDS"].split(",")]
OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/official")
OUT.mkdir(exist_ok=True)
TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]
METHODS = {"m3care_official": m3care_official(), "muse_official": muse_official()}


def eval_metrics(ctx, prob):
    y_te = np.asarray(ctx.y[ctx.test_idx], dtype=int)
    p_te = np.asarray(prob, dtype=float)[ctx.test_idx]
    thr = val_threshold(ctx, prob)
    pred_05, pred_t = (p_te >= 0.5).astype(int), (p_te >= thr).astype(int)
    return {
        "auroc": float(roc_auc_score(y_te, p_te)),
        "auprc": float(average_precision_score(y_te, p_te)),
        "recall_05": float(recall_score(y_te, pred_05, zero_division=0)),
        "f1_05": float(f1_score(y_te, pred_05, average="macro", zero_division=0)),
        "bacc_05": float(balanced_accuracy_score(y_te, pred_05)),
        "recall_tuned": float(recall_score(y_te, pred_t, zero_division=0)),
        "f1_tuned": float(f1_score(y_te, pred_t, average="macro", zero_division=0)),
        "bacc_tuned": float(balanced_accuracy_score(y_te, pred_t)),
    }


def main():
    rows = []
    for task in TASKS:
        data = load_task(task)
        for ctx in iterate_folds(data, seeds=config.SEEDS):
            for name, method in METHODS.items():
                t0 = time.time()
                prob = method(ctx)["prob"]
                rows.append(
                    dict(
                        task=task,
                        method=name,
                        seed=ctx.seed,
                        fold=ctx.fold,
                        train_s=time.time() - t0,
                        **eval_metrics(ctx, prob),
                    )
                )
                print(
                    f"{task:15s} s{ctx.seed} f{ctx.fold} {name:16s} "
                    f"AUROC {rows[-1]['auroc']:.3f} "
                    f"({rows[-1]['train_s']:.0f}s)",
                    flush=True,
                )
            pd.DataFrame(rows).to_csv(OUT / "official_results.csv", index=False)
    df = pd.DataFrame(rows)
    print(
        df.groupby(["task", "method"])[["auroc", "auprc", "recall_tuned", "bacc_tuned"]]
        .agg(["mean", "std"])
        .round(3)
    )


if __name__ == "__main__":
    main()
