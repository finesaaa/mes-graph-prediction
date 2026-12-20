# koreksi Holm-Bonferroni untuk p-value di tabel tab:ptests (paper/main_id.tex)
#
# jalankan dari root repo:
#   .venv/bin/python scripts/holm_ptests.py
# output: results/summary/ptests_holm.csv
# keluarga uji: semua sel p-value di tabel (satu keluarga), plus keluarga per metrik

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEX = (ROOT / "docs" / "paper-lama" / "main_id.tex").read_text()
COLS = [
    ("MMIST-ccRCC", "Recall"),
    ("MMIST-ccRCC", "AUROC"),
    ("UPenn-GBM", "Recall"),
    ("UPenn-GBM", "AUROC"),
    ("ODIR-5K", "Recall"),
    ("ODIR-5K", "AUROC"),
]


def holm(p):
    # p: Series; kembalikan p-value terkoreksi (monoton, dibatasi 1)
    order = p.sort_values().index
    m = len(p)
    adj, run = {}, 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return pd.Series(adj)


def parse():
    body = TEX.split("\\label{tab:ptests}")[1].split("\\bottomrule")[0]
    body = body.split("\\midrule")[1]
    rows = []
    for line in body.split("\\\\"):
        cells = [c.strip() for c in line.split("&")]
        if len(cells) != 7:
            continue
        for (task, metric), cell in zip(COLS, cells[1:]):
            m = re.search(r"(\d,\d+)\}?\s*\((\d+)\)", cell)
            if m:
                rows.append(
                    {
                        "baseline": cells[0],
                        "task": task,
                        "metric": metric,
                        "p": float(m.group(1).replace(",", ".")),
                        "wins": int(m.group(2)),
                    }
                )
    return pd.DataFrame(rows)


def main():
    df = parse()
    df["p_holm_all"] = holm(df["p"])
    df["p_holm_metric"] = df.groupby("metric")["p"].transform(lambda s: holm(s))
    df["sig_raw"] = df["p"] < 0.05
    df["sig_holm_all"] = df["p_holm_all"] < 0.05
    df["sig_holm_metric"] = df["p_holm_metric"] < 0.05
    out = ROOT / "results/summary" / "ptests_holm.csv"
    df.round(4).to_csv(out, index=False)
    print(
        len(df),
        "tests;",
        df.sig_raw.sum(),
        "raw;",
        df.sig_holm_metric.sum(),
        "Holm/metric;",
        df.sig_holm_all.sum(),
        "Holm/all",
    )
    print(df[df.sig_raw].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
