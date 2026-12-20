# experiment: apakah proposed design bergantung pada xgboost? desain sama dengan base
# learner lain
# learner: logistic regression, random forest, xgboost. untuk tiap learner, early-fusion
# polos,
# expert base saja, dan proposed design penuh dievaluasi pada split yang sama
# tanpa tuning: desain yang dibekukan sebelum seed konfirmasi
#
# jalankan:
#   MESGRAPH_SEEDS="0,1,2,3,4,5,6,7,8" MESGRAPH_OUT=results/v3c \
#     .venv/bin/python scripts/run_mes_v3c.py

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

from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.mes import (
    GatedResidualGNN,
    build_supervised_mes_graph,
    early_logit,
    eval_metrics,
    stacked_logit,
)
from mesgraph.training import predict_torch, to_batch, train_torch

OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/v3c")
OUT.mkdir(exist_ok=True)
TASKS = os.environ.get("MESGRAPH_TASKS", "mmist-ccrcc,upenn-gbm,odir-5k-binary").split(
    ","
)
LEARNERS = os.environ.get("MESGRAPH_LEARNERS", "lr,rf,xgb").split(",")


def main():
    rows = []
    for task in TASKS:
        t0 = time.time()
        data = load_task(task)
        print(f"\n=== {task} (n={data.n}) ===", flush=True)
        for ctx in iterate_folds(data, seeds=config.SEEDS):
            if ctx.fold >= int(
                os.environ.get("MESGRAPH_MAXFOLDS", 99)
            ):  # hanya untuk smoke test
                continue
            g_sup, _ = build_supervised_mes_graph(
                ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=True, n_comp=4
            )
            for learner in LEARNERS:

                def add(name, prob):
                    rows.append(
                        dict(
                            task=task,
                            learner=learner,
                            method=name,
                            seed=ctx.seed,
                            fold=ctx.fold,
                            **eval_metrics(ctx, prob),
                        )
                    )

                early, prob_early = early_logit(ctx, learner)
                add("early", prob_early)
                base = stacked_logit(ctx, learner, early)
                add("experts", 1.0 / (1.0 + np.exp(-base)))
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
                add("proposed", predict_torch(net, batch))
        print(f"finished {task} in {time.time() - t0:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "mes_v3c_results.csv", index=False)
    df = pd.DataFrame(rows)
    print(
        df.groupby(["task", "learner", "method"])[["auroc", "bacc_tuned"]]
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
