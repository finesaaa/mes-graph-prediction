# Experiment: availability-pattern experts as the base of the graph correction (component 2)
#
# base logit = stacker over per-modality experts (masked by availability) and the early-fusion expert
# the graph then corrects this base, so the base is no longer a single XGBoost on all features
#
# Usage (development seeds only, confirmation seeds are run once at the end):
#   MESGRAPH_SEEDS="0,1,2" MESGRAPH_OUT=results/v3_dev .venv/bin/python scripts/run_mes_v3.py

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
from mesgraph.baselines import _base_xgb_logit, graph_correction
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.pipelines import early_fusion
from mesgraph.splits import stratify_key
from mesgraph.training import fit_predict_sklearn, predict_torch, to_batch, train_torch

OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/v3_dev")
OUT.mkdir(exist_ok=True)
TASKS = os.environ.get("MESGRAPH_TASKS", "mmist-ccrcc,upenn-gbm,odir-5k-binary").split(",")
N_INNER = 5


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# per-modality expert logits for all patients, out-of-fold on the fit set
def _expert_logits(ctx):
    ff, y, fit, n = ctx.ff, ctx.y, ctx.fit_idx, ctx.ff.A.shape[0]
    cols = []
    for j, m in enumerate(ff.names):
        Z, obs = ff.Z[m], ff.A[:, j] == 1
        out = np.zeros(n)
        rows = fit[obs[fit]]
        if len(rows) >= 10 and len(np.unique(y[rows])) == 2:
            out[:] = _logit(fit_predict_sklearn("xgb", Z[rows], y[rows], Z, seed=ctx.seed))
            n_splits = min(N_INNER, int(np.bincount(y[rows]).min()))
            if n_splits >= 2:
                skf = StratifiedKFold(n_splits, shuffle=True, random_state=ctx.seed)
                for tr, te in skf.split(rows, y[rows]):
                    out[rows[te]] = _logit(
                        fit_predict_sklearn("xgb", Z[rows[tr]], y[rows[tr]], Z[rows[te]], seed=ctx.seed)
                    )
        out[~obs] = 0.0
        cols.append(out)
    return np.column_stack(cols)


# stacker input: masked expert logits, availability mask, and the early-fusion logit
def _stack_features(experts, A, base_logit):
    return np.column_stack([experts * A, A, base_logit])


# availability-pattern expert base: out-of-fold logit for fit patients, fitted logit for the rest
def pattern_expert_logit(ctx, C=0.5):
    key = "pe_logit"
    if key in ctx.cache:
        return ctx.cache[key]
    fit, y, A = ctx.fit_idx, ctx.y, ctx.ff.A.astype(float)
    S = _stack_features(_expert_logits(ctx), A, _base_xgb_logit(ctx, base="xgb"))

    def fit_lr(rows):
        return LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(S[rows], y[rows])

    out = fit_lr(fit).decision_function(S)
    skf = StratifiedKFold(N_INNER, shuffle=True, random_state=ctx.seed)
    for tr, te in skf.split(fit, stratify_key(y[fit], min_count=N_INNER)):
        out[fit[te]] = fit_lr(fit[tr]).decision_function(S[fit[te]])
    ctx.cache[key] = out
    return out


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
                rows.append(dict(task=task, method=name, seed=ctx.seed, fold=ctx.fold, **eval_metrics(ctx, prob)))

            add("xgb_cw", xgb_cw(ctx)["prob"])
            add("mes_orig", orig_mes(ctx)["prob"])

            base = pattern_expert_logit(ctx)
            add("pe_base", 1.0 / (1.0 + np.exp(-base)))

            g_sup, _ = build_supervised_mes_graph(ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=True, n_comp=4)
            batch = to_batch(ctx.ff, g_sup, base_logit=base)
            net = GatedResidualGNN(batch["x"].shape[1], batch["mask"].shape[1], ctx.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT)
            net = train_torch(net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed)
            add("mes_v3", predict_torch(net, batch))
        print(f"finished {task} in {time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mes_v3_results.csv", index=False)
    print(df.groupby(["task", "method"])[["auroc", "auprc", "recall_tuned", "bacc_tuned"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
