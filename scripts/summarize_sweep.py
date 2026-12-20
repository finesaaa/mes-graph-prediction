# ringkasan results/sweep: tabel per missing rate, uji berpasangan, dan angka untuk
# paper
#
#     .venv/bin/python scripts/summarize_sweep.py

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sweep"
METRICS = ["auroc", "auprc", "recall_tuned", "f1_macro_tuned", "recall_05"]


def load(study):
    files = sorted(glob.glob(str(OUT / f"{study}_*.csv")))
    return (
        pd.concat(map(pd.read_csv, files), ignore_index=True)
        if files
        else pd.DataFrame()
    )


# uji Wilcoxon berpasangan menurut seed dan fold: a dikurangi b
def paired(d, a, b, metric):
    x = d[d.method == a].set_index(["seed", "fold"])[metric]
    y = d[d.method == b].set_index(["seed", "fold"])[metric]
    diff = (x - y).dropna()
    if len(diff) < 5 or not diff.any():
        return (
            diff.mean() if len(diff) else np.nan,
            int((diff > 0).sum()),
            len(diff),
            1.0,
        )
    return diff.mean(), int((diff > 0).sum()), len(diff), wilcoxon(diff).pvalue


if __name__ == "__main__":
    for study in ["sweep", "natural"]:
        d = load(study)
        if d.empty:
            continue
        print("=" * 20, study, "n rows", len(d))
        keys = ["task", "rate"] if study == "sweep" else ["task"]
        for k, g in d.groupby(keys):
            print("\n", k)
            print(g.groupby("method")[METRICS].mean().round(3).to_string())
        out = d.groupby(keys + ["method"])[METRICS].agg(["mean", "std"]).round(4)
        out.to_csv(OUT / f"summary_{study}.csv")

    s = load("sweep")
    if not s.empty:
        rows = []
        for (task, rate), g in s.groupby(["task", "rate"]):
            for a, b in [
                ("mes_graph_hybrid", "mes_graph_naive"),
                ("mes_graph_hybrid", "xgboost"),
                ("mes_graph_mes", "mes_graph_naive"),
                ("mes_graph_hybrid", "transformer_masking"),
                ("mes_graph_hybrid", "m3care_style"),
                ("mes_graph_hybrid", "muse_style"),
                ("mes_graph_hybrid", "moddrop"),
            ]:
                for m in ["auroc", "auprc", "recall_tuned"]:
                    diff, wins, n, p = paired(g, a, b, m)
                    rows.append(
                        dict(
                            task=task,
                            rate=rate,
                            a=a,
                            b=b,
                            metric=m,
                            diff=diff,
                            wins=wins,
                            n=n,
                            p=p,
                        )
                    )
        pd.DataFrame(rows).round(4).to_csv(OUT / "paired_sweep.csv", index=False)
        print("\npaired_sweep.csv written")
