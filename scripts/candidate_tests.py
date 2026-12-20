# uji berpasangan dua kandidat model usulan vs baseline (lintas stage, seed x fold sama)
# jalankan dari root repo: .venv/bin/python scripts/candidate_tests.py
# output: results/summary/candidate_tests.csv
import glob
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = Path(".").resolve()
K = ["task", "method", "seed", "fold"]


def load(folder, tasks):
    out = []
    for f in sorted(glob.glob(f"{folder}/*_results.csv")):
        st = Path(f).name.replace("_results.csv", "")
        if st.startswith(("01", "07", "08")):
            continue
        r = pd.read_csv(f)
        p = pd.read_csv(
            f.replace("_results", "_predictions"), usecols=[*K, "y", "prob"]
        ).dropna()
        r = r[r.task.isin(tasks)]
        p = p[p.task.isin(tasks)]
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
        m = r.merge(a, on=K)
        m["stage"] = st
        out.append(m)
    return pd.concat(out)


MAIN = ["mmist-ccrcc", "upenn-gbm"]
ODIR = ["odir-5k-binary"]
df = pd.concat(
    [
        load("results", MAIN),
        load("results/nokw", ODIR),
        load("results/thr", MAIN + ODIR),
    ]
)
df = df.drop_duplicates(K + ["stage"])
cands = ["g7_residual_gcn", "graph_i4_class_weight"]
bases = [
    "xgb_i4_class_weight",
    "g0_xgb",
    "g0_mlp",
    "m1_masking",
    "f0_clinical",
    "f5_late_stacking",
    "xgb_bacc_thr",
    "xgb_i3_undersampling",
    "xgb_i2_smote",
    "graph_i0_none",
    "f7_mm_transformer",
    "g1_gcn",
]
rows = []
for t, d in df.groupby("task"):
    # satu baris per (method,seed,fold): ambil run pertama
    d = d.drop_duplicates(["method", "seed", "fold"]).set_index(
        ["method", "seed", "fold"]
    )
    for c in cands:
        for b in bases:
            if (
                c == b
                or c not in d.index.get_level_values(0)
                or b not in d.index.get_level_values(0)
            ):
                continue
            A = d.loc[c]
            B = d.loc[b]
            for met in ["recall_pos", "auroc", "f1_macro"]:
                x = (A[met] - B[met]).dropna()
                if len(x) < 10:
                    continue
                rows.append(
                    dict(
                        task=t,
                        cand=c,
                        base=b,
                        metric=met,
                        A=A[met].mean(),
                        B=B[met].mean(),
                        diff=x.mean(),
                        wins=int((x > 0).sum()),
                        n=len(x),
                        p=wilcoxon(x).pvalue if x.any() else 1,
                    )
                )
o = pd.DataFrame(rows).round(4)
o.to_csv("results/summary/candidate_tests.csv", index=False)
