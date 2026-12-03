# uji berpasangan antar method (wilcoxon di atas 15 pasangan seed x fold)
#
# jalankan dari root repo:
#   .venv/bin/python scripts/paired_tests.py
# output: results_summary/paired_tests.csv
# catatan: fold dari seed yang sama saling bergantung, jadi p-value cukup untuk
# melihat konsistensi, bukan bukti statistik yang ketat

from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["task", "method", "seed", "fold"]
METRICS = ["auroc", "recall_pos", "f1_macro", "tp"]
MAIN = ["mmist-ccrcc", "upenn-gbm"]
ODIR = ["odir-5k-binary"]

# (folder, stage, tasks, method A, method B): selisih dihitung A - B
CONTRASTS = [
    ("results", "04_missing_modality", MAIN, "m7_proposed", "m1_masking"),
    ("results_nokw", "04_missing_modality", ODIR, "m7_proposed", "m1_masking"),
    ("results", "03_weighting", MAIN, "w2_correlation", "w1_equal"),
    ("results", "03_weighting", MAIN, "w1_equal", "w0_naive"),
    ("results_nokw", "03_weighting", ODIR, "w1_equal", "w0_naive"),
    ("results", "03_graph_utilization", MAIN, "g3_gat", "g0_mlp"),
    ("results", "03_graph_utilization", MAIN, "g7_residual_gcn", "g1_gcn"),
    ("results_nokw", "03_graph_utilization", ODIR, "g7_residual_gcn", "g1_gcn"),
    ("results", "03_graph_utilization", MAIN, "g7_residual_gcn", "g0_xgb"),
    ("results_nokw", "03_graph_utilization", ODIR, "g7_residual_gcn", "g0_xgb"),
    ("results", "02_fusion", MAIN, "f8_proposed_graph", "f2_early_xgb"),
    ("results", "02_fusion", MAIN, "f0_clinical", "f8_proposed_graph"),
    ("results_nokw", "02_fusion", ODIR, "f8_proposed_graph", "f2_early_xgb"),
    ("results", "02_modality_ablation", MAIN, "full", "without_clinical"),
    ("results_nokw", "02_modality_ablation", ODIR, "full", "without_right_fundus"),
    ("results", "05_imbalance", MAIN, "graph_i4_class_weight", "graph_i0_none"),
    ("results", "05_imbalance", MAIN, "graph_i4_class_weight", "xgb_i4_class_weight"),
    (
        "results_nokw",
        "05_imbalance_lite",
        ODIR,
        "graph_i4_class_weight",
        "graph_i0_none",
    ),
    (
        "results_nokw",
        "05_imbalance_lite",
        ODIR,
        "graph_i4_class_weight",
        "xgb_i4_class_weight",
    ),
    (
        "results_thr",
        "06_threshold_matched",
        MAIN + ODIR,
        "graph_bacc_thr",
        "xgb_bacc_thr",
    ),
]


def load_stage(folder, stage, tasks):
    df_res = pd.read_csv(ROOT / folder / f"{stage}_results.csv")
    df_pred = pd.read_csv(
        ROOT / folder / f"{stage}_predictions.csv", usecols=[*KEYS, "y", "prob"]
    )
    df_res = df_res[df_res["task"].isin(tasks)]
    df_pred = df_pred[df_pred["task"].isin(tasks)].dropna(subset=["y", "prob"])

    # auroc per (seed, fold) dari prob
    scores = {
        key: roc_auc_score(g["y"], g["prob"])
        for key, g in df_pred.groupby(KEYS)
        if g["y"].nunique() > 1
    }
    df_auc = pd.Series(scores, name="auroc").rename_axis(KEYS).reset_index()
    return df_res.merge(df_auc, on=KEYS)


def main():
    rows = []
    for folder, stage, tasks, name_a, name_b in CONTRASTS:
        df_stage = load_stage(folder, stage, tasks)
        for task, df_task in df_stage.groupby("task"):
            df_a = df_task[df_task["method"] == name_a].set_index(["seed", "fold"])
            df_b = df_task[df_task["method"] == name_b].set_index(["seed", "fold"])
            if df_a.empty or df_b.empty:
                continue
            for metric in METRICS:
                diff = (df_a[metric] - df_b[metric]).dropna()
                rows.append(
                    {
                        "task": task,
                        "stage": stage,
                        "a": name_a,
                        "b": name_b,
                        "metric": metric,
                        "diff": diff.mean(),
                        "std": diff.std(),
                        "wins": int((diff > 0).sum()),
                        "n": len(diff),
                        "p_value": wilcoxon(diff).pvalue if diff.any() else 1.0,
                    }
                )

    out_dir = ROOT / "results_summary"
    out_dir.mkdir(exist_ok=True)
    df_out = pd.DataFrame(rows).round(4)
    df_out.to_csv(out_dir / "paired_tests.csv", index=False)
    print(df_out[df_out["metric"].isin(["auroc", "recall_pos"])].to_string(index=False))


if __name__ == "__main__":
    main()
