# edge weighting dengan clinical phenotype matching (cpm) dan hybrid mes + cpm
#
# w4_cpm, w5_mes_cpm      : graph model (f8) pada graph cpm dan mes + cpm
# g7_cpm, g7_mes_cpm      : koreksi graph pada xgboost (g7) dengan graph yang sama
# w1_equal, g7_hybrid     : referensi yang dijalankan ulang pada split yang sama
# odir-5k tanpa keywords, hasil ke results/cpm/
#
# jalankan dari root repo:
#     export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#     .venv/bin/python scripts/run_cpm.py

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

# harus di-set sebelum mesgraph.data diimport
config.USE_ODIR_KEYWORDS = False
config.RESULTS_DIR = ROOT / "results/cpm" / ("quick" if config.QUICK else "")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from mesgraph.data import load_task  # noqa: E402
from mesgraph.experiment import iterate_folds, run_experiment, save_table  # noqa: E402
from mesgraph.graph import edge_homophily  # noqa: E402
from mesgraph.models import ResidualGNN  # noqa: E402
from mesgraph.pipelines import proposed_graph  # noqa: E402
from mesgraph.splits import stratify_key  # noqa: E402
from mesgraph.training import (  # noqa: E402
    fit_predict_sklearn,
    logit,
    predict_torch,
    to_batch,
    train_torch,
)

TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]
SCHEMES = ["equal", "hybrid", "cpm", "mes_cpm"]


# out-of-fold logit xgboost class-weighted di fit set, model penuh untuk val/test
def base_xgb_logit(ctx, n_inner=5):
    if "base_logit" in ctx.cache:
        return ctx.cache["base_logit"]
    X, fit = ctx.ff.concat(with_mask=True), ctx.fit_idx
    prob = np.asarray(
        fit_predict_sklearn("xgb", X[fit], ctx.y[fit], X, seed=ctx.seed), dtype=float
    )
    skf = StratifiedKFold(n_inner, shuffle=True, random_state=ctx.seed)
    for tr, te in skf.split(fit, stratify_key(ctx.y[fit], min_count=n_inner)):
        prob[fit[te]] = fit_predict_sklearn(
            "xgb", X[fit[tr]], ctx.y[fit[tr]], X[fit[te]], seed=ctx.seed
        )
    ctx.cache["base_logit"] = logit(prob)
    return ctx.cache["base_logit"]


# koreksi graph (g7) dengan gcn pada skema graph yang dipilih
def residual_correction(scheme):
    def method(ctx):
        batch = to_batch(ctx.ff, ctx.graph(scheme), base_logit=base_xgb_logit(ctx))
        net = ResidualGNN(
            batch["x"].shape[1], ctx.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT
        )
        torch.nn.init.zeros_(net.head.weight)
        torch.nn.init.zeros_(net.head.bias)
        net = train_torch(
            net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed
        )
        return {"prob": predict_torch(net, batch)}

    return method


def methods(data):
    return {
        "w1_equal": proposed_graph(scheme="equal"),
        "w4_cpm": proposed_graph(scheme="cpm"),
        "w5_mes_cpm": proposed_graph(scheme="mes_cpm"),
        "g7_hybrid": residual_correction("hybrid"),
        "g7_cpm": residual_correction("cpm"),
        "g7_mes_cpm": residual_correction("mes_cpm"),
    }


# edge homophily dan density tiap skema pada test node
def graph_quality():
    rows = []
    for task in TASKS:
        data = load_task(task)
        for ctx in iterate_folds(data):
            for scheme in SCHEMES:
                g = ctx.graph(scheme)
                rows.append(
                    {
                        "task": task,
                        "seed": ctx.seed,
                        "fold": ctx.fold,
                        "scheme": scheme,
                        "homophily": edge_homophily(g.edge_index, data.y, ctx.test_idx),
                        "density": g.edge_index.shape[1]
                        / (len(data.y) * (len(ctx.fit_idx) - 1)),
                    }
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("results dir:", config.RESULTS_DIR)
    q = graph_quality()
    save_table(q, "03_cpm_graph_quality.csv")
    print(q.groupby(["task", "scheme"])[["homophily", "density"]].mean().round(4))
    run_experiment("03_cpm", methods, tasks=TASKS)
    print("done")
