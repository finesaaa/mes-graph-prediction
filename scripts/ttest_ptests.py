# paired t-test dan corrected resampled t-test (Nadeau-Bengio) untuk MES-Graph vs
# baseline
# data sama dengan tab:ptests (kandidat g7_residual_gcn, 15 split seed x fold)
#
# jalankan dari root repo:
#   .venv/bin/python scripts/ttest_ptests.py
# output: results/summary/ptests_ttest.csv
# catatan: paired t-test biasa terlalu optimistis karena fold saling bergantung;
# versi corrected memakai varians (1/n + n_test/n_train) * s^2, df = n - 1

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
K = ["task", "method", "seed", "fold"]
MAIN = ["mmist-ccrcc", "upenn-gbm"]
ODIR = ["odir-5k-binary"]
CAND = "g7_residual_gcn"
K_FOLD = 5
RATIO = 1 / (K_FOLD - 1)  # n_test / n_train pada 5-fold
BASES = {
    "XGBoost, class weighting": "xgb_i4_class_weight",
    "XGBoost, tuned threshold": "xgb_bacc_thr",
    "XGBoost, SMOTE": "xgb_i2_smote",
    "XGBoost, undersampling": "xgb_i3_undersampling",
    "MLP": "g0_mlp",
    "Multimodal transformer": "f7_mm_transformer",
    "Transformer, masking": "m1_masking",
    "Clinical modality only": "f0_clinical",
    "Late stacking": "f5_late_stacking",
    "GNN-only, GCN": "g1_gcn",
}


def load(folder, tasks):
    out = []
    for f in sorted(glob.glob(str(ROOT / folder / "*_results.csv"))):
        stage = Path(f).name.replace("_results.csv", "")
        if stage.startswith(("01", "07", "08")):
            continue
        r = pd.read_csv(f)
        p = pd.read_csv(
            f.replace("_results", "_predictions"), usecols=[*K, "y", "prob"]
        ).dropna()
        r, p = r[r.task.isin(tasks)], p[p.task.isin(tasks)]
        a = (
            pd.Series(
                {
                    k: roc_auc_score(g.y, g.prob)
                    for k, g in p.groupby(K)
                    if g.y.nunique() > 1
                },
                name="auroc",
            )
            .rename_axis(K)
            .reset_index()
        )
        out.append(r.merge(a, on=K))
    return pd.concat(out)


def holm(p):
    order = p.sort_values().index
    m, run, adj = len(p), 0.0, {}
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return pd.Series(adj)


def main():
    df = pd.concat(
        [
            load("results", MAIN),
            load("results/nokw", ODIR),
            load("results/thr", MAIN + ODIR),
        ]
    )
    rows = []
    for task, d in df.groupby("task"):
        d = d.drop_duplicates(["method", "seed", "fold"]).set_index(
            ["method", "seed", "fold"]
        )
        methods = set(d.index.get_level_values(0))
        for name, base in BASES.items():
            if base not in methods or CAND not in methods:
                continue
            for metric in ["recall_pos", "auroc"]:
                x = (d.loc[CAND][metric] - d.loc[base][metric]).dropna()
                n = len(x)
                if n < 10:
                    continue
                m, s = x.mean(), x.std(ddof=1)
                t_naive = m / (s / np.sqrt(n)) if s > 0 else np.nan
                t_corr = m / np.sqrt((1 / n + RATIO) * s**2) if s > 0 else np.nan
                rows.append(
                    {
                        "baseline": name,
                        "task": task,
                        "metric": metric,
                        "diff": m,
                        "n": n,
                        "p_t": 2 * stats.t.sf(abs(t_naive), n - 1),
                        "p_t_corrected": 2 * stats.t.sf(abs(t_corr), n - 1),
                        "p_wilcoxon": stats.wilcoxon(x).pvalue if x.any() else 1.0,
                    }
                )
    out = pd.DataFrame(rows)
    out["p_t_corrected_holm"] = out.groupby("metric")["p_t_corrected"].transform(
        lambda s: holm(s)
    )
    out = out.round(4)
    out.to_csv(ROOT / "results/summary" / "ptests_ttest.csv", index=False)
    print(len(out), "tests")
    for c in ["p_wilcoxon", "p_t", "p_t_corrected", "p_t_corrected_holm"]:
        print(c, int((out[c] < 0.05).sum()))
    print(
        out[
            (out.baseline == "XGBoost, class weighting")
            | (out.baseline == "Transformer, masking")
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
