# experiment: class balancing di dalam expert per modality pada pattern-expert base
# varian: class weight (default v3), random undersampling, smote
# hanya base yang dievaluasi, graph hanya menambah sedikit sehingga dilewati
#
# jalankan (hanya seed development):
#   MESGRAPH_SEEDS="0,1,2,3,4,5" MESGRAPH_OUT=results/v3b_dev \
#     .venv/bin/python scripts/run_mes_v3b.py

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
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from mesgraph import config

config.USE_ODIR_KEYWORDS = False  # harus di-set sebelum mesgraph.data diimport

from mesgraph.baselines import _base_xgb_logit
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.mes import N_INNER, eval_metrics, stack_features, to_logit
from mesgraph.pipelines import early_fusion
from mesgraph.training import fit_predict_sklearn

OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/v3b_dev")
OUT.mkdir(exist_ok=True)
TASKS = os.environ.get("MESGRAPH_TASKS", "mmist-ccrcc,upenn-gbm,odir-5k-binary").split(
    ","
)


# resample baris training satu expert, bukan baris yang diprediksi
def _resample(X, y, mode, seed):
    if mode == "cw":
        return X, y, True
    counts = np.bincount(y)
    # pakai class weight jika positif terlalu sedikit atau rasio sudah di atas target
    if counts.min() < 6 or counts[1] / counts[0] >= 0.5:
        return X, y, True
    if mode == "us":
        Xr, yr = RandomUnderSampler(
            sampling_strategy=0.5, random_state=seed
        ).fit_resample(X, y)
    else:
        Xr, yr = SMOTE(
            sampling_strategy=0.5,
            k_neighbors=min(5, min(np.bincount(y)) - 1),
            random_state=seed,
        ).fit_resample(X, y)
    return Xr, yr, False


def _fit_expert(Xtr, ytr, Xpred, mode, seed):
    Xr, yr, cw = _resample(Xtr, ytr, mode, seed)
    return to_logit(
        fit_predict_sklearn("xgb", Xr, yr, Xpred, class_weight=cw, seed=seed)
    )


def _expert_logits(ctx, mode):
    ff, y, fit, n = ctx.ff, ctx.y, ctx.fit_idx, ctx.ff.A.shape[0]
    cols = []
    for j, m in enumerate(ff.names):
        Z, obs = ff.Z[m], ff.A[:, j] == 1
        out = np.zeros(n)
        rows = fit[obs[fit]]
        if len(rows) >= 10 and len(np.unique(y[rows])) == 2:
            out[:] = _fit_expert(Z[rows], y[rows], Z, mode, ctx.seed)
            n_splits = min(N_INNER, int(np.bincount(y[rows]).min()))
            if n_splits >= 2:
                skf = StratifiedKFold(n_splits, shuffle=True, random_state=ctx.seed)
                for tr, te in skf.split(rows, y[rows]):
                    out[rows[te]] = _fit_expert(
                        Z[rows[tr]], y[rows[tr]], Z[rows[te]], mode, ctx.seed
                    )
        out[~obs] = 0.0
        cols.append(out)
    return np.column_stack(cols)


def pattern_expert_prob(ctx, mode, C=0.5):
    fit, y, A = ctx.fit_idx, ctx.y, ctx.ff.A.astype(float)
    S = stack_features(_expert_logits(ctx, mode), A, _base_xgb_logit(ctx, base="xgb"))
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(
        S[fit], y[fit]
    )
    return 1.0 / (1.0 + np.exp(-lr.decision_function(S)))


def main():
    rows = []
    for task in TASKS:
        t0 = time.time()
        data = load_task(task)
        print(f"\n=== {task} (n={data.n}) ===", flush=True)
        xgb_cw = early_fusion(model="xgb", imbalance="class_weight")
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
            for mode in ["cw", "us", "smote"]:
                add(f"pe_{mode}", pattern_expert_prob(ctx, mode))
        print(f"finished {task} in {time.time() - t0:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mes_v3b_results.csv", index=False)
    print(
        df.groupby(["task", "method"])[
            ["auroc", "recall_tuned", "bacc_tuned", "bacc_05"]
        ]
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
