# Experiment: is the proposed design tied to XGBoost? Same design with other base learners.
# learners: logistic regression, random forest, XGBoost. For each learner the plain early-fusion
# model, the expert base alone, and the full proposed design are evaluated on the same splits.
# no tuning: the design is the one frozen before the confirmation seeds
#
# Usage:
#   MESGRAPH_SEEDS="0,1,2,3,4,5,6,7,8" MESGRAPH_OUT=results/v3c .venv/bin/python scripts/run_mes_v3c.py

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from mesgraph import config
config.USE_ODIR_KEYWORDS = False  # must be set before importing mesgraph.data

from run_mes_v2 import GatedResidualGNN, build_supervised_mes_graph, eval_metrics
from run_mes_v3 import N_INNER, _logit, _stack_features
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.splits import stratify_key
from mesgraph.training import fit_predict_sklearn, predict_torch, to_batch, train_torch

OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/v3c")
OUT.mkdir(exist_ok=True)
TASKS = os.environ.get("MESGRAPH_TASKS", "mmist-ccrcc,upenn-gbm,odir-5k-binary").split(",")
LEARNERS = os.environ.get("MESGRAPH_LEARNERS", "lr,rf,xgb").split(",")


# one entry point for all learners, class-weighted, probabilities of the positive class
def fit_predict(learner, Xtr, ytr, Xpred, seed):
    if learner in ("lr", "xgb"):
        return fit_predict_sklearn(learner, Xtr, ytr, Xpred, seed=seed)
    if len(np.unique(ytr)) < 2:
        return np.full(len(Xpred), float(ytr[0]))
    rf = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=4, random_state=seed)
    return rf.fit(Xtr, ytr).predict_proba(Xpred)[:, 1]


# out-of-fold logits on the fit set, logits of the model fitted on the whole fit set elsewhere
def early_logit(ctx, learner):
    X, fit = ctx.ff.concat(with_mask=True), ctx.fit_idx
    prob = np.asarray(fit_predict(learner, X[fit], ctx.y[fit], X, ctx.seed), dtype=float)
    skf = StratifiedKFold(N_INNER, shuffle=True, random_state=ctx.seed)
    for tr, te in skf.split(fit, stratify_key(ctx.y[fit], min_count=N_INNER)):
        prob[fit[te]] = fit_predict(learner, X[fit[tr]], ctx.y[fit[tr]], X[fit[te]], ctx.seed)
    return _logit(prob), prob


def expert_logits(ctx, learner):
    ff, y, fit, n = ctx.ff, ctx.y, ctx.fit_idx, ctx.ff.A.shape[0]
    cols = []
    for j, m in enumerate(ff.names):
        Z, obs = ff.Z[m], ff.A[:, j] == 1
        out = np.zeros(n)
        rows = fit[obs[fit]]
        if len(rows) >= 10 and len(np.unique(y[rows])) == 2:
            out[:] = _logit(fit_predict(learner, Z[rows], y[rows], Z, ctx.seed))
            k = min(N_INNER, int(np.bincount(y[rows]).min()))
            if k >= 2:
                for tr, te in StratifiedKFold(k, shuffle=True, random_state=ctx.seed).split(rows, y[rows]):
                    out[rows[te]] = _logit(fit_predict(learner, Z[rows[tr]], y[rows[tr]], Z[rows[te]], ctx.seed))
        out[~obs] = 0.0
        cols.append(out)
    return np.column_stack(cols)


def stacked_logit(ctx, learner, early, C=0.5):
    fit, y, A = ctx.fit_idx, ctx.y, ctx.ff.A.astype(float)
    S = _stack_features(expert_logits(ctx, learner), A, early)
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
            if ctx.fold >= int(os.environ.get("MESGRAPH_MAXFOLDS", 99)):  # smoke tests only
                continue
            g_sup, _ = build_supervised_mes_graph(ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=True, n_comp=4)
            for learner in LEARNERS:
                def add(name, prob):
                    rows.append(dict(task=task, learner=learner, method=name, seed=ctx.seed, fold=ctx.fold, **eval_metrics(ctx, prob)))
                early, prob_early = early_logit(ctx, learner)
                add("early", prob_early)
                base = stacked_logit(ctx, learner, early)
                add("experts", 1.0 / (1.0 + np.exp(-base)))
                batch = to_batch(ctx.ff, g_sup, base_logit=base)
                net = GatedResidualGNN(batch["x"].shape[1], batch["mask"].shape[1], ctx.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT)
                net = train_torch(net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed)
                add("proposed", predict_torch(net, batch))
        print(f"finished {task} in {time.time() - t0:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "mes_v3c_results.csv", index=False)
    df = pd.DataFrame(rows)
    print(df.groupby(["task", "learner", "method"])[["auroc", "bacc_tuned"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
