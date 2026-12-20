# diagnosis pada seed development: auroc expert per modality (xgb vs logistic
# regression) dan varian stacker pada MMIST
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from mesgraph import config

config.USE_ODIR_KEYWORDS = False
from mesgraph.baselines import _base_xgb_logit
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.mes import N_INNER, expert_logits, stack_features


def lr_experts(ctx, C):
    ff, y, fit, n = ctx.ff, ctx.y, ctx.fit_idx, ctx.ff.A.shape[0]
    cols = []
    for j, m in enumerate(ff.names):
        Z, obs = ff.Z[m], ff.A[:, j] == 1
        out = np.zeros(n)
        rows = fit[obs[fit]]
        mk = lambda: LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
        if len(rows) >= 10 and len(np.unique(y[rows])) == 2:
            out[:] = mk().fit(Z[rows], y[rows]).decision_function(Z)
            k = min(N_INNER, int(np.bincount(y[rows]).min()))
            if k >= 2:
                for tr, te in StratifiedKFold(
                    k, shuffle=True, random_state=ctx.seed
                ).split(rows, y[rows]):
                    out[rows[te]] = (
                        mk()
                        .fit(Z[rows[tr]], y[rows[tr]])
                        .decision_function(Z[rows[te]])
                    )
        out[~obs] = 0.0
        cols.append(out)
    return np.column_stack(cols)


def stack_auc(ctx, E, C_st, with_base=True):
    A = ctx.ff.A.astype(float)
    S = stack_features(
        E, A, _base_xgb_logit(ctx, base="xgb") if with_base else np.zeros(len(A))
    )
    fit = ctx.fit_idx
    lr = LogisticRegression(C=C_st, class_weight="balanced", max_iter=2000).fit(
        S[fit], ctx.y[fit]
    )
    s = lr.decision_function(S)
    return roc_auc_score(ctx.y[ctx.test_idx], s[ctx.test_idx])


data = load_task("mmist-ccrcc")
rows = []
for ctx in iterate_folds(data, seeds=[0, 1, 2, 3, 4, 5]):
    te, y = ctx.test_idx, ctx.y
    Ex = expert_logits(ctx, "xgb")
    r = dict(seed=ctx.seed, fold=ctx.fold)
    for j, m in enumerate(ctx.ff.names):
        obs = ctx.ff.A[te, j] == 1
        if obs.sum() > 5 and len(np.unique(y[te][obs])) == 2:
            r[f"xgb_{m}"] = roc_auc_score(y[te][obs], Ex[te][obs, j])
    for C in [0.01, 0.1]:
        El = lr_experts(ctx, C)
        for j, m in enumerate(ctx.ff.names):
            obs = ctx.ff.A[te, j] == 1
            if obs.sum() > 5 and len(np.unique(y[te][obs])) == 2:
                r[f"lr{C}_{m}"] = roc_auc_score(y[te][obs], El[te][obs, j])
        r[f"stack_lr{C}"] = stack_auc(ctx, El, 0.5)
        r[f"stack_lr{C}_nobase"] = stack_auc(ctx, El, 0.5, with_base=False)
    for Cs in [0.05, 0.5]:
        r[f"stack_xgb_C{Cs}"] = stack_auc(ctx, Ex, Cs)
    rows.append(r)
d = pd.DataFrame(rows)
print(d.drop(columns=["seed", "fold"]).mean().round(3).to_string())
