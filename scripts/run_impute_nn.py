# imputation graph (neighmean, onehop, diffusion) dan prediksi (xgboost, catboost, mlp
# ala MeD-3D,
# koreksi graph) pada MMIST-ccRCC dengan embedding Med3D CT dan MRI
#
# nama metode: <imputer>__<prediktor>, imputer none = hanya masking
#
# jalankan dari root repo:
#     .venv/bin/python scripts/run_impute_nn.py
#     MESGRAPH_QUICK=1 .venv/bin/python scripts/run_impute_nn.py   # smoke test

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

config.RESULTS_DIR = ROOT / "results/impute" / ("quick" if config.QUICK else "")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from mesgraph.experiment import run_experiment  # noqa: E402
from mesgraph.impute_graph import IMPUTERS  # noqa: E402
from mesgraph.models import MeD3DFusion, ResidualGNN  # noqa: E402
from mesgraph.pipelines import early_fusion  # noqa: E402
from mesgraph.splits import stratify_key  # noqa: E402
from mesgraph.training import (  # noqa: E402
    fit_predict_sklearn,
    logit,
    predict_torch,
    to_batch,
    train_torch,
)

TASKS = ["mmist-ccrcc-ct-mri", "mmist-ccrcc-ct-mri-full618"]
IMPUTE_KINDS = ["none", "neighmean", "onehop", "diffusion"]
BASES = ["xgb", "cat"]


# ff setelah imputation, di-cache per fold
def imputed(ctx, kind):
    key = ("ff", kind)
    if key not in ctx.cache:
        ctx.cache[key] = (
            ctx.ff if kind == "none" else IMPUTERS[kind](ctx.ff, ctx.graph("hybrid"))
        )
    return ctx.cache[key]


# out-of-fold logit base model pada matriks fitur hasil imputation
def base_logit(ctx, kind, base, n_inner=5):
    key = ("base", kind, base)
    if key in ctx.cache:
        return ctx.cache[key]
    X, fit = imputed(ctx, kind).concat(with_mask=True), ctx.fit_idx
    prob = np.asarray(
        fit_predict_sklearn(base, X[fit], ctx.y[fit], X, seed=ctx.seed), dtype=float
    )
    skf = StratifiedKFold(n_inner, shuffle=True, random_state=ctx.seed)
    for tr, te in skf.split(fit, stratify_key(ctx.y[fit], min_count=n_inner)):
        prob[fit[te]] = fit_predict_sklearn(
            base, X[fit[tr]], ctx.y[fit[tr]], X[fit[te]], seed=ctx.seed
        )
    ctx.cache[key] = logit(prob)
    return ctx.cache[key]


def graph_correction_imputed(kind, base):
    def method(ctx):
        batch = to_batch(
            imputed(ctx, kind),
            ctx.graph("hybrid"),
            base_logit=base_logit(ctx, kind, base),
        )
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


def mlp_med3d(kind, use_mask):
    def method(ctx):
        ff = imputed(ctx, kind)
        batch = to_batch(ff)
        net = MeD3DFusion(ff.dims, ctx.out_dim, use_mask=use_mask)
        net = train_torch(
            net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed
        )
        return {"prob": predict_torch(net, batch)}

    return method


def methods(data):
    out = {}
    for kind in IMPUTE_KINDS:
        for base in BASES:
            out[f"{kind}__{base}"] = early_fusion(
                model=base,
                imbalance="class_weight",
                ff_fn=lambda ctx, k=kind: imputed(ctx, k),
            )
            out[f"{kind}__{base}_graph"] = graph_correction_imputed(kind, base)
        out[f"{kind}__mlp_med3d"] = mlp_med3d(kind, use_mask=False)
        out[f"{kind}__mlp_med3d_mask"] = mlp_med3d(kind, use_mask=True)
    return out


if __name__ == "__main__":
    print("results dir:", config.RESULTS_DIR)
    run_experiment("06_impute", methods, tasks=TASKS)
    print("done")
