import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/confirm"
RATIO = 0.25  # n_test / n_train pada split 5-fold
GROUPS = {"Seeds 0-2": [0, 1, 2], "Seeds 3-5": [3, 4, 5], "Seeds 6-8": [6, 7, 8]}
TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]
V3_FILES = [
    "results/v3_dev/mes_v3_results.csv",
    "results/v3_dev_b/mes_v3_results.csv",
    "results/v3_dev2/mes_v3_results.csv",
    "results/v3_confirm/mes_v3_results.csv",
]
OFFICIAL_FILES = [
    "results/official/official_results.csv",
    "results/official_s345/official_results.csv",
    "results/official_s678/official_results.csv",
]
# kolom hasil tiap method sesuai nama di file csv
NAMES = {
    "xgb_cw": "XGBoost (class-weighted)",
    "mes_orig": "MES-Graph w/o expert base, gate",
    "pe_base": "MES-Graph w/o graph",
    "mes_v3": "MES-Graph (proposed)",
    "muse_official": "MUSE (official)",
    "m3care_official": "M3Care (official)",
}
# perbandingan berpasangan untuk tabel signifikansi
TESTS = [
    ("mes_v3", "xgb_cw"),
    ("mes_v3", "muse_official"),
    ("mes_v3", "m3care_official"),
]


# koreksi holm step-down untuk deretan p value
def holm(p):
    order = p.sort_values().index
    m, run, adj = len(p), 0.0, {}
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return pd.Series(adj)


# p value corrected resampled t-test (nadeau dan bengio)
def corrected_t_p(diff):
    n = len(diff)
    t = diff.mean() / np.sqrt((1 / n + RATIO) * diff.var(ddof=1))
    return 2 * stats.t.sf(abs(t), n - 1)


# gabung auroc semua method, split, dan cohort ke satu dataframe
def load_auroc():
    v3 = pd.concat([pd.read_csv(ROOT / f) for f in V3_FILES])
    v3 = v3.drop_duplicates(["task", "method", "seed", "fold"])
    off = pd.concat([pd.read_csv(ROOT / f) for f in OFFICIAL_FILES])
    cols = ["task", "method", "seed", "fold", "auroc"]
    return pd.concat([v3[cols], off[cols]])


# mean auroc per grup seed dan semua split, dengan std lintas semua split
def confirm_table(df):
    rows = []
    for task in TASKS:
        for key, name in NAMES.items():
            d = df[(df.task == task) & (df.method == key)]
            row = {"cohort": task, "method": name}
            for label, seeds in GROUPS.items():
                row[label] = d[d.seed.isin(seeds)].auroc.mean()
            row["All splits mean"] = d.auroc.mean()
            row["All splits sd"] = d.auroc.std()
            row["n"] = len(d)
            rows.append(row)
    return pd.DataFrame(rows)


# uji berpasangan proposed design terhadap baseline pada semua split
def test_table(df):
    rows = []
    for task in TASKS:
        wide = df[df.task == task].pivot_table(
            index=["seed", "fold"], columns="method", values="auroc"
        )
        for a, b in TESTS:
            diff = (wide[a] - wide[b]).dropna()
            rows.append(
                {
                    "cohort": task,
                    "a": NAMES[a],
                    "b": NAMES[b],
                    "d_auroc": diff.mean(),
                    "wins": int((diff > 0).sum()),
                    "n": len(diff),
                    "p_wilcoxon": stats.wilcoxon(diff).pvalue,
                    "p_t_corrected": corrected_t_p(diff),
                }
            )
    out = pd.DataFrame(rows)
    out["p_t_corrected_holm"] = holm(out.p_t_corrected)
    out["p_wilcoxon_holm"] = holm(out.p_wilcoxon)
    return out


# efek graph correction pada expert base per grup seed
def graph_effect(df):
    rows = []
    for task in TASKS:
        wide = df[df.task == task].pivot_table(
            index=["seed", "fold"], columns="method", values="auroc"
        )
        for label, seeds in {**GROUPS, "All splits": list(range(9))}.items():
            sub = wide[wide.index.get_level_values("seed").isin(seeds)]
            diff = (sub["mes_v3"] - sub["pe_base"]).dropna()
            rows.append(
                {
                    "cohort": task,
                    "group": label,
                    "d_auroc": diff.mean(),
                    "wins": int((diff > 0).sum()),
                    "n": len(diff),
                    "p_wilcoxon": stats.wilcoxon(diff).pvalue,
                    "p_t_corrected": corrected_t_p(diff),
                }
            )
    return pd.DataFrame(rows)


# auroc tiga base learner dari run penukaran learner
def learners_table():
    d = pd.read_csv(ROOT / "results/v3c/mes_v3c_results.csv")
    return d.groupby(["task", "learner", "method"]).auroc.mean().unstack()


# auroc proposed design dengan dan tanpa availability mask
def nomask_table():
    d = pd.read_csv(ROOT / "results/nomask/nomask_results.csv")
    d = d[d.method == "proposed"]
    wide = d.pivot_table(
        index=["task", "seed", "fold"], columns="variant", values="auroc"
    )
    rows = []
    for task in TASKS:
        diff = (wide.loc[task]["mask"] - wide.loc[task]["nomask"]).dropna()
        rows.append(
            {
                "cohort": task,
                "mask": wide.loc[task]["mask"].mean(),
                "nomask": wide.loc[task]["nomask"].mean(),
                "splits_nomask_higher": int((diff < 0).sum()),
                "n": len(diff),
                "p_wilcoxon": stats.wilcoxon(diff).pvalue,
            }
        )
    return pd.DataFrame(rows)


# simpan semua tabel ke csv lalu tampilkan
def main():
    OUT.mkdir(exist_ok=True)
    df = load_auroc()
    tables = {
        "confirm": confirm_table(df),
        "tests": test_table(df),
        "graph_effect": graph_effect(df),
        "learners": learners_table().reset_index(),
        "nomask": nomask_table(),
    }
    for name, table in tables.items():
        table.round(4).to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n== {name}")
        print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
