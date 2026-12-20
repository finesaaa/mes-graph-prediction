import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]
OFF = ["results/official/official_results.csv"]
COLS = [
    "auroc",
    "auprc",
    "bacc_05",
    "f1_05",
    "bacc_tuned",
    "f1_tuned",
    "recall_05",
    "recall_tuned",
]


# baca dan gabung file csv, ambil baris pertama tiap split
def read(files):
    d = pd.concat([pd.read_csv(ROOT / f) for f in files])
    return d.drop_duplicates(["task", "method", "seed", "fold"])


# mean tiap metric per cohort dan method pada seed 0 sampai 2 (15 split per sel)
def extensions_table():
    v2 = read(["results/v2/mes_v2_results.csv"])
    v3 = read(
        ["results/v3_dev/mes_v3_results.csv", "results/v3_dev_b/mes_v3_results.csv"]
    )
    v2 = v2[v2.method.isin(["xgb_cw", "mes_orig", "mes_v2_sup_cw"])]
    v3 = v3[v3.method.isin(["mes_v3", "pe_base"])]
    d = pd.concat([v2, v3])
    return d.groupby(["task", "method"])[COLS].mean()


# auroc dan tuned recall method missing-modality pada seed 0 sampai 2
def natural_table():
    nat = pd.concat(
        [pd.read_csv(f) for f in sorted((ROOT / "results/sweep").glob("natural_*.csv"))]
    )
    nat = nat[nat.method.isin(["xgboost", "transformer_masking", "moddrop"])]
    a = nat.groupby(["task", "method"])[["auroc", "recall_tuned"]].mean()
    off = (
        pd.read_csv(ROOT / OFF[0])
        .groupby(["task", "method"])[["auroc", "recall_tuned"]]
        .mean()
    )
    v3 = read(
        ["results/v3_dev/mes_v3_results.csv", "results/v3_dev_b/mes_v3_results.csv"]
    )
    mes = (
        v3[v3.method == "mes_v3"]
        .groupby(["task", "method"])[["auroc", "recall_tuned"]]
        .mean()
    )
    return pd.concat([a, off, mes])


# recall, specificity, dan precision pada tuned threshold lintas sembilan seed
def perclass_table():
    p = pd.read_csv(ROOT / "results/error_v3/predictions.csv", low_memory=False)
    rows = []
    for (task, method), g in p.groupby(["task", "method"]):
        tp = ((g.y == 1) & (g.pred_tuned == 1)).sum()
        fn = ((g.y == 1) & (g.pred_tuned == 0)).sum()
        tn = ((g.y == 0) & (g.pred_tuned == 0)).sum()
        fp = ((g.y == 0) & (g.pred_tuned == 1)).sum()
        rows.append(
            {
                "task": task,
                "method": method,
                "recall": tp / (tp + fn),
                "specificity": tn / (tn + fp),
                "precision": tp / (tp + fp),
            }
        )
    return pd.DataFrame(rows)


# kematian yang terlewat semua model pada tuned threshold, dengan jumlah modality
def always_missed():
    p = pd.read_csv(ROOT / "results/error_v3/predictions.csv", low_memory=False)
    p = p[p.method.isin(["xgb_cw", "expert_base", "proposed"])]
    out = []
    for task, g in p.groupby("task"):
        pos = g[g.y == 1]
        miss = pos.groupby(["seed", "patient_id"]).pred_tuned.max() == 0
        # patient yang terlewat di setiap seed
        miss_all = miss.groupby(level="patient_id").all()
        n_pat = pos.patient_id.nunique()
        navail = pos.groupby("patient_id").n_available.first()
        out.append(
            {
                "task": task,
                "missed_every_seed": int(miss_all.sum()),
                "positives": n_pat,
                "mean_modalities_missed": navail[miss_all[miss_all].index].mean(),
                "mean_modalities_other": navail[miss_all[~miss_all].index].mean(),
            }
        )
    return pd.DataFrame(out)


# baris unimodal, fusion, dan graph dari summary stage
def fusion_table():
    a = pd.read_csv(ROOT / "results/summary/all_stages.csv")
    a = a[a.stage == "02_fusion"]
    return a[["task", "method", "auroc", "f1_macro", "recall_pos"]]


# edge homophily dan auroc downstream per scheme edge weighting
def weighting_table():
    parts = []
    for f in ["results/nokw/03_graph_quality_summary.csv"]:
        parts.append(pd.read_csv(ROOT / f))
    q = pd.read_csv(ROOT / "results/cpm/03_cpm_graph_quality.csv")
    return pd.concat(parts), q.head(3)


def main():
    pd.set_option("display.width", 250)
    for name, f in [
        ("extensions", extensions_table),
        ("natural", natural_table),
        ("perclass", perclass_table),
        ("always_missed", always_missed),
        ("fusion", fusion_table),
    ]:
        print(f"\n== {name}")
        print(f().round(3).to_string())
    w, q = weighting_table()
    print("\n== weighting (nokw)\n", w.to_string(), "\n", q.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
