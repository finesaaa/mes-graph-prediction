# full pipeline: training (resumable) -> metrik per stage (termasuk auroc) -> ranking per dataset
#
# jalankan dari root repo:
#   .venv/bin/python scripts/run_pipeline.py                  # semua stage
#   .venv/bin/python scripts/run_pipeline.py --only report    # hanya agregasi, tanpa training
#   .venv/bin/python scripts/run_pipeline.py --only odir thr  # pilih stage
#   MESGRAPH_QUICK=1 .venv/bin/python scripts/run_pipeline.py # smoke test
#   --with-notebooks: jalankan notebook 02-05 untuk mmist dan upenn (butuh pip install nbconvert)

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/summary"

# macos: tanpa dua env var ini torch dan xgboost segfault (libomp ganda)
ENV = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "OMP_NUM_THREADS": "1"}

NOTEBOOKS = [
    "02_multimodal_fusion_experiments",
    "03_graph_utilization_experiments",
    "04_missing_modality_experiments",
    "05_class_imbalance_experiments",
]

# mmist dan upenn dari results/, odir dari results/nokw/ karena keyword menyebabkan leakage
MAIN_TASKS = ["mmist-ccrcc", "upenn-gbm"]
ODIR_TASK = ["odir-5k-binary"]
SOURCES = [
    ("results", "02_fusion", MAIN_TASKS),
    ("results", "02_modality_ablation", MAIN_TASKS),
    ("results", "03_graph_utilization", MAIN_TASKS),
    ("results", "03_weighting", MAIN_TASKS),
    ("results", "04_missing_modality", MAIN_TASKS),
    ("results", "05_combined", MAIN_TASKS),
    ("results", "05_imbalance", MAIN_TASKS),
    ("results/nokw", "02_fusion", ODIR_TASK),
    ("results/nokw", "02_modality_ablation", ODIR_TASK),
    ("results/nokw", "03_graph_utilization", ODIR_TASK),
    ("results/nokw", "03_weighting", ODIR_TASK),
    ("results/nokw", "04_missing_modality", ODIR_TASK),
    ("results/nokw", "05_combined", ODIR_TASK),
    ("results/nokw", "05_imbalance_lite", ODIR_TASK),
    ("results/thr", "06_threshold_matched", MAIN_TASKS + ODIR_TASK),
]

# metrik utama per dataset: positif jarang -> recall dulu, hampir seimbang -> auroc dan f1 macro
PRIORITY = {
    "mmist-ccrcc": ["recall_pos", "auroc", "precision_pos", "f1_macro"],
    "odir-5k-binary": ["recall_pos", "auroc", "f1_macro", "precision_pos"],
    "upenn-gbm": ["auroc", "f1_macro", "recall_pos", "precision_pos"],
}
METRICS = [
    "auroc",
    "recall_pos",
    "precision_pos",
    "accuracy",
    "f1_macro",
    "balanced_accuracy",
    "tp",
    "fp",
    "fn",
    "tn",
]


def run_script(name):
    print(f"\n=== {name}", flush=True)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name)], cwd=ROOT, env=ENV, check=True
    )


def run_notebooks():
    for nb in NOTEBOOKS:
        print(f"\n=== notebook {nb}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                str(ROOT / "notebooks" / f"{nb}.ipynb"),
            ],
            cwd=ROOT,
            env=ENV,
            check=True,
        )


def fold_auroc(df_pred):
    # auroc dihitung per (seed, fold) dari prob, lalu dirata-rata di summary
    keys = ["task", "method", "seed", "fold"]
    scores = {
        key: roc_auc_score(g["y"], g["prob"]) if g["y"].nunique() > 1 else float("nan")
        for key, g in df_pred.dropna(subset=["y", "prob"]).groupby(keys)
    }
    df_auc = pd.Series(scores, name="auroc").rename_axis(keys).reset_index()
    return df_auc


def summarize_stage(folder, name, tasks):
    base = ROOT / folder
    path_res = base / f"{name}_results.csv"
    path_pred = base / f"{name}_predictions.csv"
    if not (path_res.exists() and path_pred.exists()):
        print(f"  lewati {folder}/{name} (csv belum ada)")
        return None

    keys = ["task", "method", "seed", "fold"]
    df_res = pd.read_csv(path_res)
    df_pred = pd.read_csv(path_pred, usecols=[*keys, "y", "prob"])
    df_res = df_res[df_res["task"].isin(tasks)]
    df_pred = df_pred[df_pred["task"].isin(tasks)]

    df_fold = df_res.merge(fold_auroc(df_pred), on=keys)
    cols = [c for c in METRICS if c in df_fold.columns]
    group = df_fold.groupby(["task", "method"])[cols]
    df_stage = group.mean().join(group.std().add_suffix("_std")).reset_index()
    df_stage.insert(0, "stage", name)
    df_stage.insert(0, "source", folder)
    return df_stage


def build_report():
    OUT_DIR.mkdir(exist_ok=True)
    parts = [summarize_stage(*src) for src in SOURCES]
    df_all = pd.concat([p for p in parts if p is not None], ignore_index=True)
    df_all.round(4).to_csv(OUT_DIR / "all_stages.csv", index=False)

    # ranking: urut sesuai prioritas metrik tiap dataset, ablation bukan kandidat model
    df_cand = df_all[df_all["stage"] != "02_modality_ablation"]
    df_top = pd.concat(
        [
            df_cand[df_cand["task"] == task]
            .sort_values(order, ascending=False)
            .head(10)
            for task, order in PRIORITY.items()
        ],
        ignore_index=True,
    )
    df_top.round(4).to_csv(OUT_DIR / "top10_per_dataset.csv", index=False)

    # pemenang tiap stage, dinilai dengan metrik prioritas pertama dataset itu
    df_best = pd.DataFrame(
        [
            g.sort_values(PRIORITY[task][0], ascending=False).iloc[0]
            for (task, _), g in df_all.groupby(["task", "stage"])
        ]
    )
    cols_best = [
        "task",
        "stage",
        "method",
        "auroc",
        "recall_pos",
        "precision_pos",
        "f1_macro",
        "accuracy",
        "tp",
    ]
    df_best[cols_best].round(4).to_csv(OUT_DIR / "best_per_stage.csv", index=False)

    cols_show = [
        "stage",
        "method",
        "auroc",
        "recall_pos",
        "precision_pos",
        "f1_macro",
        "accuracy",
        "tp",
    ]
    for task, order in PRIORITY.items():
        print(f"\n=== top 5 {task} (urut: {' > '.join(order)})")
        df_show = df_top[df_top["task"] == task].head(5)[cols_show]
        print(df_show.round(3).to_string(index=False))
    print(f"\ntersimpan di {OUT_DIR.relative_to(ROOT)}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only", nargs="+", choices=["notebooks", "odir", "thr", "report"]
    )
    parser.add_argument("--with-notebooks", action="store_true")
    args = parser.parse_args()

    stages = set(args.only or ["odir", "thr", "report"])
    if args.with_notebooks:
        stages.add("notebooks")

    if "notebooks" in stages:
        run_notebooks()
    if "odir" in stages:
        run_script("run_odir_nokeywords.py")
    if "thr" in stages:
        run_script("run_threshold_matched.py")
    if "report" in stages:
        build_report()


if __name__ == "__main__":
    main()
