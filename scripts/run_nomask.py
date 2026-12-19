# Experiment: does the design depend on the availability mask as an input feature?
# the mask is removed from the stacker and from the early-fusion model, the graph is unchanged
# experts still return a zero logit for a missing modality, so missingness is only reduced, not removed
# no tuning: same frozen design, xgboost learner, all nine seeds
#
# Usage:
#   MESGRAPH_SEEDS="0,1,2,3,4,5,6,7,8" MESGRAPH_OUT=results/nomask .venv/bin/python scripts/run_nomask.py

import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from mesgraph import config
config.USE_ODIR_KEYWORDS = False  # must be set before importing mesgraph.data

from run_mes_v2 import GatedResidualGNN, build_supervised_mes_graph, eval_metrics
from run_mes_v3 import N_INNER, _logit
from run_mes_v3c import early_logit, expert_logits, fit_predict
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.splits import stratify_key
from mesgraph.training import predict_torch, to_batch, train_torch

OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/nomask")
OUT.mkdir(exist_ok=True)
TASKS = os.environ.get("MESGRAPH_TASKS", "mmist-ccrcc,upenn-gbm,odir-5k-binary").split(",")


# early-fusion logits without the availability mask in the feature matrix
def early_logit_nomask(ctx):
    X, fit = ctx.ff.concat(with_mask=False), ctx.fit_idx
    prob = np.asarray(fit_predict("xgb", X[fit], ctx.y[fit], X, ctx.seed), dtype=float)
    skf = StratifiedKFold(N_INNER, shuffle=True, random_state=ctx.seed)
    for tr, te in skf.split(fit, stratify_key(ctx.y[fit], min_count=N_INNER)):
        prob[fit[te]] = fit_predict("xgb", X[fit[tr]], ctx.y[fit[tr]], X[fit[te]], ctx.seed)
    return _logit(prob), prob


# stacker with or without the availability vector as input
def stacked(ctx, experts, early, use_mask, C=0.5):
    fit, y, A = ctx.fit_idx, ctx.y, ctx.ff.A.astype(float)
    cols = [experts * A] + ([A] if use_mask else []) + [early]
    S = np.column_stack(cols)
    mk = lambda: LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    out = mk().fit(S[fit], y[fit]).decision_function(S)
    for tr, te in StratifiedKFold(N_INNER, shuffle=True, random_state=ctx.seed).split(fit, stratify_key(y[fit], min_count=N_INNER)):
        out[fit[te]] = mk().fit(S[fit[tr]], y[fit[tr]]).decision_function(S[fit[te]])
    return out


def main():
    rows = []
    for task in TASKS:
        t0 = time.time()
        data = load_task(task)
        print(f"\n=== {task} (n={data.n}) ===", flush=True)
        for ctx in iterate_folds(data, seeds=config.SEEDS):
            g_sup, _ = build_supervised_mes_graph(ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=True, n_comp=4)
            experts = expert_logits(ctx, "xgb")
            for variant, use_mask in (("mask", True), ("nomask", False)):
                def add(name, prob):
                    rows.append(dict(task=task, variant=variant, method=name, seed=ctx.seed, fold=ctx.fold, **eval_metrics(ctx, prob)))
                early, prob_early = early_logit(ctx, "xgb") if use_mask else early_logit_nomask(ctx)
                add("early", prob_early)
                base = stacked(ctx, experts, early, use_mask)
                add("experts", 1.0 / (1.0 + np.exp(-base)))
                batch = to_batch(ctx.ff, g_sup, base_logit=base)
                net = GatedResidualGNN(batch["x"].shape[1], batch["mask"].shape[1], ctx.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT)
                net = train_torch(net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed)
                add("proposed", predict_torch(net, batch))
        print(f"finished {task} in {time.time() - t0:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "nomask_results.csv", index=False)
    df = pd.DataFrame(rows)
    print(df.groupby(["task", "variant", "method"])[["auroc", "auprc", "bacc_tuned"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
