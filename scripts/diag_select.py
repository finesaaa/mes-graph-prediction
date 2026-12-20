# diagnosis pada seed development: seleksi expert di stacker (L1 dan threshold auroc
# inner-OOF), semua cohort
import os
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

from mesgraph import config

config.USE_ODIR_KEYWORDS = False
from mesgraph.baselines import _base_xgb_logit
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.mes import expert_logits, stack_features


def auc(ctx, s):
    return roc_auc_score(ctx.y[ctx.test_idx], s[ctx.test_idx])


rows = []
for task in os.environ.get("TASKS", "mmist-ccrcc,upenn-gbm,odir-5k-binary").split(","):
    data = load_task(task)
    for ctx in iterate_folds(data, seeds=[0, 1, 2, 3, 4, 5]):
        E, A, y, fit = (
            expert_logits(ctx, "xgb"),
            ctx.ff.A.astype(float),
            ctx.y,
            ctx.fit_idx,
        )
        base = _base_xgb_logit(ctx, base="xgb")
        r = dict(task=task, seed=ctx.seed, fold=ctx.fold)
        S = stack_features(E, A, base)
        r["v3_stack"] = auc(
            ctx,
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)
            .fit(S[fit], y[fit])
            .decision_function(S),
        )
        for C in [0.05, 0.2]:
            lr = LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=C,
                class_weight="balanced",
                max_iter=2000,
            ).fit(S[fit], y[fit])
            r[f"l1_C{C}"] = auc(ctx, lr.decision_function(S))
        # simpan hanya expert dengan auroc out-of-fold di fit set di atas threshold
        keep_auc = []
        for j in range(E.shape[1]):
            obs = fit[A[fit, j] == 1]
            keep_auc.append(
                roc_auc_score(y[obs], E[obs, j])
                if len(obs) > 10 and len(np.unique(y[obs])) == 2
                else 0.5
            )
        for thr in [0.55, 0.60]:
            keep = np.array(keep_auc) > thr
            Es = E * keep[None, :]
            S2 = stack_features(Es, A * keep[None, :], base)
            r[f"sel{thr}"] = auc(
                ctx,
                LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)
                .fit(S2[fit], y[fit])
                .decision_function(S2),
            )
        rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(ROOT / "results/v3b_dev" / "diag_select.csv", index=False)
print(
    d.groupby("task")
    .mean(numeric_only=True)
    .drop(columns=["seed", "fold"])
    .round(3)
    .to_string()
)
