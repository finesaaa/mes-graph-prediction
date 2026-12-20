# experiment tambahan: baseline ulang (mmist) dan odir multilabel tanpa keyword
#
# - 07_baseline_rerun : clinical+genomic saja (baseline terbaik paper mmist) di split
# kita
# - 07_odir_multilabel: odir-5k multilabel tanpa keyword (keyword menurunkan label)
# hasil ke results/extra/ (quick mode: results/extra/quick/), resumable
#
# jalankan dari root repo (macOS: dua env var di bawah wajib):
#     export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#     .venv/bin/python scripts/run_extra.py
#     MESGRAPH_QUICK=1 .venv/bin/python scripts/run_extra.py   # smoke test

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

# harus di-set SEBELUM mesgraph.data diimport
config.USE_ODIR_KEYWORDS = False
config.RESULTS_DIR = ROOT / "results/extra" / ("quick" if config.QUICK else "")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from mesgraph.experiment import run_experiment  # noqa: E402
from mesgraph.models import ResidualGNN  # noqa: E402
from mesgraph.pipelines import early_fusion, proposed_graph  # noqa: E402
from mesgraph.preprocess import FoldFeatures  # noqa: E402
from mesgraph.splits import stratify_key  # noqa: E402
from mesgraph.training import (  # noqa: E402
    fit_predict_sklearn,
    logit,
    predict_torch,
    to_batch,
    train_torch,
)


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# pertahankan hanya modality tertentu
def keep_modalities(keep):
    def ff_fn(ctx):
        cols = [ctx.ff.names.index(m) for m in keep]
        return FoldFeatures(
            {m: ctx.ff.Z[m] for m in keep}, ctx.ff.A[:, cols], list(keep)
        )

    return ff_fn


# base logit xgboost out-of-fold di fit set (sama seperti g7 di notebook 03)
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


# logit akhir = base logit xgboost + residual dari graph
def residual_correction(conv):
    def method(ctx):
        batch = to_batch(ctx.ff, ctx.graph("hybrid"), base_logit=base_xgb_logit(ctx))
        net = ResidualGNN(
            batch["x"].shape[1], ctx.out_dim, conv, config.HIDDEN_DIM, config.DROPOUT
        )
        torch.nn.init.zeros_(net.head.weight)
        torch.nn.init.zeros_(net.head.bias)
        net = train_torch(
            net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed
        )
        return {"prob": predict_torch(net, batch)}

    return method


def baseline_methods(data):
    cg = keep_modalities(["clinical", "genomic"])
    return {
        "b0_clingen_lr": early_fusion("lr", ff_fn=cg),
        "b0_clingen_xgb": early_fusion("xgb", ff_fn=cg),
        "b1_all_xgb": early_fusion("xgb"),
        "b2_proposed_graph": proposed_graph(),
    }


def odir_methods(data):
    return {
        "g0_xgb": early_fusion("xgb"),
        "f1_early_lr": early_fusion("lr"),
        "f8_proposed_graph": proposed_graph(),
        "g7_residual_gcn": residual_correction("gcn"),
    }


steps = [
    (
        "07_baseline_rerun",
        lambda: run_experiment(
            "07_baseline_rerun", baseline_methods, tasks=["mmist-ccrcc"]
        ),
    ),
    (
        "07_odir_multilabel",
        lambda: run_experiment(
            "07_odir_multilabel", odir_methods, tasks=["odir-5k-multilabel"]
        ),
    ),
]
t0 = time.time()
for name, fn in steps:
    stamp(f"START {name}")
    fn()
    stamp(f"DONE  {name} (total {(time.time() - t0) / 60:.1f} min)")
stamp("ALL DONE")
