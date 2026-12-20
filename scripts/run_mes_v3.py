# experiment: availability-pattern expert sebagai base untuk graph correction (komponen
# 2)
#
# base logit = stacker atas expert per modality (di-mask availability) dan expert
# early-fusion
# graph lalu mengoreksi base ini, jadi base bukan lagi satu xgboost pada semua fitur
#
# jalankan (hanya seed development, seed konfirmasi dijalankan sekali di akhir):
#   MESGRAPH_SEEDS="0,1,2" MESGRAPH_OUT=results/v3_dev \
#     .venv/bin/python scripts/run_mes_v3.py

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

from mesgraph.baselines import graph_correction
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.mes import (
    GatedResidualGNN,
    build_supervised_mes_graph,
    eval_metrics,
    pattern_expert_logit,
)
from mesgraph.pipelines import early_fusion
from mesgraph.training import predict_torch, to_batch, train_torch

OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/v3_dev")
OUT.mkdir(exist_ok=True)
TASKS = os.environ.get("MESGRAPH_TASKS", "mmist-ccrcc,upenn-gbm,odir-5k-binary").split(
    ","
)


def main():
    rows = []
    for task in TASKS:
        t0 = time.time()
        data = load_task(task)
        print(f"\n=== {task} (n={data.n}) ===", flush=True)
        xgb_cw = early_fusion(model="xgb", imbalance="class_weight")
        orig_mes = graph_correction("hybrid", base="xgb")

        for ctx in iterate_folds(data, seeds=config.SEEDS):

            def add(name, prob):
                rows.append(
                    dict(
                        task=task,
                        method=name,
                        seed=ctx.seed,
                        fold=ctx.fold,
                        **eval_metrics(ctx, prob),
                    )
                )

            add("xgb_cw", xgb_cw(ctx)["prob"])
            add("mes_orig", orig_mes(ctx)["prob"])

            base = pattern_expert_logit(ctx)
            add("pe_base", 1.0 / (1.0 + np.exp(-base)))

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
            add("mes_v3", predict_torch(net, batch))
        print(f"finished {task} in {time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mes_v3_results.csv", index=False)
    print(
        df.groupby(["task", "method"])[["auroc", "auprc", "recall_tuned", "bacc_tuned"]]
        .agg(["mean", "std"])
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
