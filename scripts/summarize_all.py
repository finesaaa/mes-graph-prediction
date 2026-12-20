# ringkasan semua ablation baru (med3d, imputation, prediksi neural, set fitur)
# auroc per split dari prediksi, uji wilcoxon berpasangan pada 15 split, koreksi Holm
# per keluarga uji dan metrik
#
# jalankan dari root repo:
#     .venv/bin/python scripts/summarize_all.py

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/summary"
OUT.mkdir(exist_ok=True)
SOURCES = [
    ("results/med3d", "05_med3d"),
    ("results/impute", "06_impute"),
    ("results/features", "07_features"),
]
METRICS = ["auroc", "recall_pos", "balanced_accuracy"]


def load(folder, name):
    res = pd.read_csv(ROOT / folder / f"{name}_results.csv")
    pred = pd.read_csv(ROOT / folder / f"{name}_predictions.csv")
    auc = (
        pred.groupby(["task", "method", "seed", "fold"])
        .apply(lambda g: roc_auc_score(g["y"], g["prob"]))
        .rename("auroc")
        .reset_index()
    )
    return res.merge(auc, on=["task", "method", "seed", "fold"])


R = pd.concat([load(f, n) for f, n in SOURCES], ignore_index=True)
R.to_csv(OUT / "new_ablations_results.csv", index=False)
summary = R.groupby(["task", "method"])[METRICS].agg(["mean", "std"]).round(4)
summary.to_csv(OUT / "new_ablations_summary.csv")


def paired(ta, ma, tb, mb, metric):
    a = R[(R.task == ta) & (R.method == ma)].set_index(["seed", "fold"])[metric]
    b = R[(R.task == tb) & (R.method == mb)].set_index(["seed", "fold"])[metric]
    a, b = a.align(b, join="inner")
    if len(a) == 0:
        return None
    d = b - a
    p = wilcoxon(b, a).pvalue if (d != 0).any() else 1.0
    return {"diff": d.mean(), "wins": int((d > 0).sum()), "n": len(d), "p": p}


rows = []


def add(family, label, ta, ma, tb, mb):
    for metric in METRICS:
        r = paired(ta, ma, tb, mb, metric)
        if r:
            rows.append({"family": family, "comparison": label, "metric": metric, **r})


T580 = "mmist-ccrcc"
CTMRI = "mmist-ccrcc-ct_med3d-mri_med3d"
SETTINGS = [
    (T580, "mmist-ccrcc-ct_med3d", CTMRI),
    ("mmist-ccrcc-full618", None, CTMRI + "-full618"),
]

# 1) med3d dibanding fitur saat ini
for base_t, mid_t, full_t in SETTINGS:
    for m in sorted(R[R.task == base_t].method.unique()):
        for t in (mid_t, full_t):
            if t:
                add("med3d_vs_current", f"{t} vs {base_t} | {m}", base_t, m, t, m)

# 2) koreksi graph dibanding base model yang sama
for t in sorted(R.task.unique()):
    for b in ("xgb", "lgbm", "cat"):
        if ((R.task == t) & (R.method == f"{b}_class_weight")).any():
            add(
                "graph_vs_base",
                f"{t} | {b}",
                t,
                f"{b}_class_weight",
                t,
                f"{b}_graph_correction",
            )
    for kind in ("none", "neighmean", "onehop", "diffusion"):
        for b in ("xgb", "cat"):
            if ((R.task == t) & (R.method == f"{kind}__{b}_graph")).any():
                add(
                    "graph_vs_base",
                    f"{t} | {kind} | {b}",
                    t,
                    f"{kind}__{b}",
                    t,
                    f"{kind}__{b}_graph",
                )

# 3) imputation dibanding masking saja, per prediktor
for t in (CTMRI, CTMRI + "-full618"):
    for pred in ("xgb", "xgb_graph", "cat", "cat_graph", "mlp_med3d", "mlp_med3d_mask"):
        for kind in ("neighmean", "onehop", "diffusion"):
            add(
                "imputation_vs_mask",
                f"{t} | {kind} | {pred}",
                t,
                f"none__{pred}",
                t,
                f"{kind}__{pred}",
            )

# 4) mlp ala med3d dibanding xgboost (masking saja)
for t in (CTMRI, CTMRI + "-full618"):
    for pred in ("mlp_med3d", "mlp_med3d_mask"):
        add("mlp_vs_xgb", f"{t} | {pred}", t, "none__xgb", t, f"none__{pred}")

# 5) set fitur: clinical + genomic saja, dan kolom ke-15
for suffix in ("", "-full618"):
    allf = T580 + suffix
    for b in ("xgb", "lgbm", "cat"):
        for meth in (f"{b}_class_weight", f"{b}_graph_correction"):
            add(
                "features",
                f"clingen vs all | {meth}{suffix}",
                allf,
                meth,
                f"mmist-ccrcc-clingen{suffix}",
                meth,
            )
            add(
                "features",
                f"clingen+src vs clingen | {meth}{suffix}",
                f"mmist-ccrcc-clingen{suffix}",
                meth,
                f"mmist-ccrcc-clingen-src{suffix}",
                meth,
            )
            add(
                "features",
                f"all+src vs all | {meth}{suffix}",
                allf,
                meth,
                f"mmist-ccrcc-src{suffix}",
                meth,
            )

tests = pd.DataFrame(rows)


# koreksi Holm dalam tiap (family, metric)
def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


tests["p_holm"] = np.nan
for _, idx in tests.groupby(["family", "metric"]).groups.items():
    tests.loc[idx, "p_holm"] = holm(tests.loc[idx, "p"])
tests.to_csv(OUT / "new_ablations_tests.csv", index=False)

print("jumlah uji per keluarga dan metrik, dan yang lolos p < 0,05 (mentah / Holm):")
g = tests.groupby(["family", "metric"])
print(
    pd.DataFrame(
        {
            "n": g.size(),
            "p<.05": g.p.apply(lambda s: int((s < 0.05).sum())),
            "holm<.05": g.p_holm.apply(lambda s: int((s < 0.05).sum())),
        }
    ).to_string()
)
