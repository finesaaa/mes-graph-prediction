# analisis konfirmasi hasil run_mes_v2.py: mean +- SD, wilcoxon berpasangan,
# corrected resampled t-test (nadeau-bengio), dan holm atas sembilan perbandingan
# auroc (3 cohort x {proposed vs xgb, basic vs xgb, proposed vs basic})
#
# jalankan:
#   .venv/bin/python scripts/analyze_mes_v2.py results/v2 results/v2_fresh
# output: <folder>/mes_v2_summary.csv dan <folder>/mes_v2_tests.csv

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
K_FOLD = 5
RATIO = 1 / (K_FOLD - 1)  # n_test / n_train
NAMES = {
    "xgb_cw": "XGBoost",
    "mes_orig": "MES-Graph (basic)",
    "mes_v2_sup_cw": "MES-Graph (proposed)",
}
PAIRS = [
    ("mes_v2_sup_cw", "xgb_cw"),
    ("mes_orig", "xgb_cw"),
    ("mes_v2_sup_cw", "mes_orig"),
]
METRICS = [
    "auroc",
    "auprc",
    "bacc_05",
    "f1_05",
    "bacc_tuned",
    "f1_tuned",
    "recall_05",
    "recall_tuned",
]


def holm(p):
    order = p.sort_values().index
    m, run, adj = len(p), 0.0, {}
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return pd.Series(adj)


def analyze(folder):
    df = pd.read_csv(ROOT / folder / "mes_v2_results.csv")
    df = df[df.method.isin(NAMES)]
    summ = df.groupby(["task", "method"])[METRICS].agg(["mean", "std"]).round(3)
    summ.to_csv(ROOT / folder / "mes_v2_summary.csv")

    rows = []
    for task, d in df.groupby("task"):
        d = d.set_index(["method", "seed", "fold"]).sort_index()
        for a, b in PAIRS:
            x = (d.loc[a]["auroc"] - d.loc[b]["auroc"]).values
            n, m, s = len(x), x.mean(), x.std(ddof=1)
            t_corr = m / np.sqrt((1 / n + RATIO) * s**2)
            rows.append(
                dict(
                    task=task,
                    a=NAMES[a],
                    b=NAMES[b],
                    d_auroc=m,
                    sd=s,
                    wins=int((x > 0).sum()),
                    n=n,
                    p_wilcoxon=stats.wilcoxon(x).pvalue,
                    p_t_corrected=2 * stats.t.sf(abs(t_corr), n - 1),
                )
            )
    t = pd.DataFrame(rows)
    t["p_wilcoxon_holm"] = holm(t.p_wilcoxon)
    t["p_t_corrected_holm"] = holm(t.p_t_corrected)
    t = t.round(4)
    t.to_csv(ROOT / folder / "mes_v2_tests.csv", index=False)

    seeds = sorted(df.seed.unique())
    print(
        f"\n######## {folder}  (seeds {seeds}, "
        f"{len(df) // len(NAMES) // df.task.nunique()} splits)"
    )
    for task in df.task.unique():
        print(f"\n{task}")
        for meth, name in NAMES.items():
            r = summ.loc[(task, meth)]
            print(
                f"  {name:22s} AUROC {r[('auroc','mean')]:.3f} "
                f"± {r[('auroc','std')]:.3f}  "
                f"AUPRC {r[('auprc','mean')]:.3f} ± {r[('auprc','std')]:.3f}  "
                f"BAcc0.5 {r[('bacc_05','mean')]:.3f}  "
                f"BAccT {r[('bacc_tuned','mean')]:.3f}"
            )
    print()
    print(t.to_string(index=False))


if __name__ == "__main__":
    for folder in sys.argv[1:] or ["results/v2"]:
        analyze(folder)
