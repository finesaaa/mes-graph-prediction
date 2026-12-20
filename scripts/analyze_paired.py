# selisih berpasangan proposed design terhadap baseline utama (tabel paired)
#
#     .venv/bin/python scripts/analyze_paired.py
#
# recall diambil pada threshold default proposed design (0.5), auroc pada seed 0 sampai
# 2

from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]
KEY = ["task", "seed", "fold"]
SEEDS = [0, 1, 2]


# baca file csv dan ambil baris pertama tiap split
def read(files):
    d = pd.concat([pd.read_csv(ROOT / f) for f in files])
    return d.drop_duplicates(["task", "method", "seed", "fold"])


# auroc satu method per split, dihitung dari prediksi test yang tersimpan
def auroc_from_predictions(file, method):
    pred = pd.read_csv(ROOT / file, low_memory=False)
    pred = pred[(pred.method == method) & pred.task.isin(TASKS)].dropna(
        subset=["y", "prob"]
    )
    if pred.empty:
        return pd.DataFrame(columns=KEY + ["auroc"])
    out = pred.groupby(KEY).apply(
        lambda g: roc_auc_score(g.y, g.prob), include_groups=False
    )
    return out.rename("auroc").reset_index()


# recall dan auroc per split dari csv stage, satu dataframe per baseline
# mmist dan upenn dari results/, odir dari results/nokw (tanpa diagnostic keywords)
def stage_baseline(stage, method):
    folders = {
        "mmist-ccrcc": "results",
        "upenn-gbm": "results",
        "odir-5k-binary": "results/nokw",
    }
    frames = []
    for folder in sorted(set(folders.values())):
        file = f"{folder}/{stage}"
        if not (ROOT / file).exists():
            continue
        tasks = [task for task, f in folders.items() if f == folder]
        res = read([file]).query("method == @method and task in @tasks")
        pred = auroc_from_predictions(file.replace("_results", "_predictions"), method)
        pred = pred[pred.task.isin(tasks)]
        if not res.empty and not pred.empty:
            frames.append(res[KEY + ["recall_pos"]].merge(pred, on=KEY))
    d = pd.concat(frames)
    return d[d.seed.isin(SEEDS)].rename(columns={"recall_pos": "recall"})


# proposed design: recall pada 0.5 dan auroc dari run development seed 0 sampai 2
def proposed():
    v3 = read(
        ["results/v3_dev/mes_v3_results.csv", "results/v3_dev_b/mes_v3_results.csv"]
    )
    d = v3[v3.method == "mes_v3"]
    return d[KEY + ["recall_05", "auroc"]].rename(columns={"recall_05": "recall"})


# baseline sesuai urutan tabel
def baselines():
    v2 = read(["results/v2/mes_v2_results.csv"]).query("method == 'xgb_cw'")
    thr = read(["results/thr/06_threshold_matched_results.csv"]).query(
        "method == 'xgb_bacc_thr'"
    )
    return {
        "XGBoost, class weighting": v2[KEY + ["recall_05", "auroc"]].rename(
            columns={"recall_05": "recall"}
        ),
        "XGBoost, tuned threshold": thr[KEY + ["recall_pos"]].rename(
            columns={"recall_pos": "recall"}
        ),
        "Transformer, masking": stage_baseline(
            "04_missing_modality_results.csv", "m1_masking"
        ),
        "Clinical modality only": stage_baseline(
            "02_fusion_results.csv", "f0_clinical"
        ),
        "GNN-only, GCN": stage_baseline("03_graph_utilization_results.csv", "g1_gcn"),
    }


# selisih mean dan p wilcoxon proposed design terhadap satu baseline
def compare(prop, base, metric):
    if metric not in base.columns:
        return None
    m = prop.merge(base[KEY + [metric]], on=KEY, suffixes=("", "_base")).dropna()
    if m.empty:
        return None
    diff = m[metric] - m[f"{metric}_base"]
    p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
    return diff.mean(), p


def main():
    prop = proposed()
    rows = []
    for name, base in baselines().items():
        for task in TASKS:
            for metric in ["recall", "auroc"]:
                res = compare(prop[prop.task == task], base[base.task == task], metric)
                if res is not None:
                    rows.append(
                        dict(
                            baseline=name,
                            task=task,
                            metric=metric,
                            diff=res[0],
                            p=res[1],
                        )
                    )
    out = pd.DataFrame(rows)
    out_dir = ROOT / "results" / "confirm"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "paired_baselines.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
