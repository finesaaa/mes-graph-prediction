# ringkas hasil results/extra: AUROC dihitung dari prob per (seed, fold), lalu
# dirata-rata
# jalankan dari root repo: .venv/bin/python scripts/summarize_extra.py

from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extra"


def binary_summary(name):
    df_res = pd.read_csv(OUT / f"{name}_results.csv")
    df_pred = pd.read_csv(OUT / f"{name}_predictions.csv")

    auc = (
        df_pred.groupby(["task", "method", "seed", "fold"])
        .apply(lambda g: roc_auc_score(g["y"], g["prob"]))
        .rename("auroc")
        .reset_index()
    )
    df_all = df_res.merge(auc, on=["task", "method", "seed", "fold"])
    cols = [
        "auroc",
        "precision_pos",
        "accuracy",
        "f1_macro",
        "recall_pos",
        "balanced_accuracy",
    ]
    return df_all.groupby(["task", "method"])[cols].mean().round(3)


def multilabel_summary(name):
    df_res = pd.read_csv(OUT / f"{name}_results.csv")
    cols = [
        c
        for c in df_res.columns
        if c not in ("task", "method", "seed", "fold", "n_test", "seconds")
    ]
    return df_res.groupby(["task", "method"])[cols].mean(numeric_only=True).round(3)


# macro AUC: auc per label per (seed, fold), dirata-rata lintas label lalu lintas fold
def multilabel_auc(name):
    df_pred = pd.read_csv(OUT / f"{name}_predictions.csv")
    labels = [c[2:] for c in df_pred.columns if c.startswith("y_")]

    def macro_auc(g):
        return pd.Series(
            [roc_auc_score(g[f"y_{l}"], g[f"prob_{l}"]) for l in labels]
        ).mean()

    auc = df_pred.groupby(["task", "method", "seed", "fold"]).apply(macro_auc)
    return auc.groupby(["task", "method"]).mean().round(3).rename("macro_auc")


if __name__ == "__main__":
    df_base = binary_summary("07_baseline_rerun")
    df_base.to_csv(OUT / "07_baseline_rerun_summary_auroc.csv")
    print(df_base)
    if (OUT / "07_odir_multilabel_results.csv").exists():
        df_multi = multilabel_summary("07_odir_multilabel")
        df_multi.to_csv(OUT / "07_odir_multilabel_summary_mean.csv")
        df_multi = df_multi.join(multilabel_auc("07_odir_multilabel"))
        df_multi.to_csv(OUT / "07_odir_multilabel_summary_mean.csv")
        print(df_multi.T)
