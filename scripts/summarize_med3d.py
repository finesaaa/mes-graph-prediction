# ringkasan ablation med3d: auroc per split dari prediksi, mean per setting, uji
# wilcoxon berpasangan
#
# jalankan dari root repo:
#     .venv/bin/python scripts/summarize_med3d.py

import warnings
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "results/med3d"

pred = pd.read_csv(OUT / "05_med3d_predictions.csv")
res = pd.read_csv(OUT / "05_med3d_results.csv")

# auroc per (task, method, seed, fold)
auc = (
    pred.groupby(["task", "method", "seed", "fold"])
    .apply(lambda g: roc_auc_score(g["y"], g["prob"]))
    .rename("auroc")
    .reset_index()
)
res = res.merge(auc, on=["task", "method", "seed", "fold"])
res.to_csv(OUT / "05_med3d_results_auroc.csv", index=False)

metrics = ["auroc", "recall_pos", "balanced_accuracy"]
summary = res.groupby(["task", "method"])[metrics].agg(["mean", "std"]).round(3)
summary.to_csv(OUT / "05_med3d_summary_auroc.csv")
print(res.groupby(["task", "method"])[metrics].mean().round(3).to_string())


# selisih mean dan uji wilcoxon dua sisi pada 15 split berpasangan (seed, fold)
def paired(task_a, method_a, task_b, method_b, metric):
    a = res[(res.task == task_a) & (res.method == method_a)].set_index(
        ["seed", "fold"]
    )[metric]
    b = res[(res.task == task_b) & (res.method == method_b)].set_index(
        ["seed", "fold"]
    )[metric]
    a, b = a.align(b, join="inner")
    d = b - a
    p = wilcoxon(b, a).pvalue if (d != 0).any() else 1.0
    return {
        "metric": metric,
        "diff": d.mean(),
        "wins": int((d > 0).sum()),
        "n": len(d),
        "p": p,
    }


tasks_os12 = ["mmist-ccrcc", "mmist-ccrcc-ct_med3d", "mmist-ccrcc-ct_med3d-mri_med3d"]
tasks_618 = ["mmist-ccrcc-full618", "mmist-ccrcc-ct_med3d-mri_med3d-full618"]
bases = ["xgb", "lgbm", "cat"]
rows = []
# 1) efek menambah med3d (setting lain dibanding fitur saat ini), per metode
for group in (tasks_os12, tasks_618):
    for t in group[1:]:
        for m in sorted(res.method.unique()):
            rows.append(
                {
                    "cmp": f"{t} vs {group[0]}",
                    "method": m,
                    **paired(group[0], m, t, m, "auroc"),
                }
            )
            rows.append(
                {
                    "cmp": f"{t} vs {group[0]}",
                    "method": m,
                    **paired(group[0], m, t, m, "recall_pos"),
                }
            )
# 2) efek koreksi graph terhadap base model yang sama, tiap setting
for t in tasks_os12 + tasks_618:
    for b in bases:
        for metric in ("auroc", "recall_pos", "balanced_accuracy"):
            rows.append(
                {
                    "cmp": f"graph vs base @ {t}",
                    "method": b,
                    **paired(
                        t, f"{b}_class_weight", t, f"{b}_graph_correction", metric
                    ),
                }
            )
tests = pd.DataFrame(rows)
tests.to_csv(OUT / "05_med3d_tests.csv", index=False)
print("\n== med3d vs fitur saat ini (diff = baru - lama)")
print(tests[~tests.cmp.str.startswith("graph")].round(4).to_string(index=False))
print("\n== koreksi graph vs base (diff = graph - base)")
print(tests[tests.cmp.str.startswith("graph")].round(4).to_string(index=False))
