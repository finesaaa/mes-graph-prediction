# error analysis proposed design: prediksi test per patient dari XGBoost, expert base,
# dan MES-Graph pada sembilan seed, dengan threshold 0.5 dan threshold hasil tuning di
# validation set
#
# jalankan:
#   MESGRAPH_SEEDS="0,1,2,3,4,5,6,7,8" .venv/bin/python scripts/run_error_v3.py

import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from mesgraph import config

config.USE_ODIR_KEYWORDS = False  # harus di-set sebelum mesgraph.data diimport

from mesgraph.baselines import val_threshold
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.mes import (
    GatedResidualGNN,
    build_supervised_mes_graph,
    pattern_expert_logit,
)
from mesgraph.pipelines import early_fusion
from mesgraph.training import predict_torch, to_batch, train_torch

OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/error_v3")
OUT.mkdir(exist_ok=True)
TASKS = os.environ.get("MESGRAPH_TASKS", "mmist-ccrcc,upenn-gbm,odir-5k-binary").split(
    ","
)


# satu baris per test patient, dengan kedua threshold
def frame(data, ctx, method, prob):
    te = ctx.test_idx
    prob = np.asarray(prob, dtype=float)
    thr = val_threshold(ctx, prob)
    return pd.DataFrame(
        {
            "task": data.name,
            "method": method,
            "seed": ctx.seed,
            "fold": ctx.fold,
            "patient_id": data.patient_ids[te],
            "n_available": ctx.ff.A[te].sum(axis=1).astype(int),
            "y": np.asarray(data.y[te], dtype=int),
            "prob": prob[te],
            "threshold": thr,
            "pred_05": (prob[te] >= 0.5).astype(int),
            "pred_tuned": (prob[te] >= thr).astype(int),
        }
    )


def main():
    parts = []
    for task in TASKS:
        t0 = time.time()
        data = load_task(task)
        print(f"\n=== {task} (n={data.n}) ===", flush=True)
        xgb_cw = early_fusion(model="xgb", imbalance="class_weight")
        for ctx in iterate_folds(data, seeds=config.SEEDS):
            parts.append(frame(data, ctx, "xgb_cw", xgb_cw(ctx)["prob"]))
            base = pattern_expert_logit(ctx)
            parts.append(frame(data, ctx, "expert_base", 1.0 / (1.0 + np.exp(-base))))
            g_sup, _ = build_supervised_mes_graph(
                ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=True, n_comp=4
            )
            batch = to_batch(ctx.ff, g_sup, base_logit=base)
            net = GatedResidualGNN(
                batch["x"].shape[1],
                batch["mask"].shape[1],
                ctx.out_dim,
                "gcn",
                config.HIDDEN_DIM,
                config.DROPOUT,
            )
            net = train_torch(
                net,
                batch,
                ctx.y,
                ctx.fit_idx,
                ctx.val_idx,
                "class_weight",
                seed=ctx.seed,
            )
            parts.append(frame(data, ctx, "proposed", predict_torch(net, batch)))
        print(f"finished {task} in {time.time() - t0:.1f}s", flush=True)
        pd.concat(parts).to_csv(OUT / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
