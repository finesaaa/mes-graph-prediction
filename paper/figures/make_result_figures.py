# figur hasil paper: gaya bersih, satu plot per figure, angka desimal memakai koma
#
#     .venv/bin/python paper/figures/make_result_figures.py

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

BLUE, NAVY, LIGHT, AMBER, GREY = "#2B4FD6", "#1B2D57", "#9EC5F8", "#E8A33A", "#8A8A8A"
COHORT = {"mmist": BLUE, "upenn": AMBER, "odir": NAVY}
COHORT_NAME = {"mmist": "MMIST-ccRCC", "upenn": "UPenn-GBM", "odir": "ODIR-5K"}

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.labelcolor": "#222222",
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def comma(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def fig_paired():
    # selisih recall MES-Graph dikurangi baseline; True = p < 0,05
    rows = [
        ("XGBoost, class weighting", (0.479, True), (0.065, True), (0.115, True)),
        ("XGBoost, tuned threshold", (0.170, True), (0.063, False), (-0.062, True)),
        ("XGBoost, SMOTE", (0.358, True), (0.058, True), None),
        ("XGBoost, undersampling", (-0.024, False), (-0.019, False), (0.044, True)),
        ("MLP", (0.182, True), (0.093, True), None),
        ("Multimodal transformer", (0.091, True), (-0.014, False), (-0.017, False)),
        ("Transformer, masking", (0.127, True), (-0.004, False), (-0.007, False)),
        ("Clinical modality only", (0.061, False), (-0.020, False), None),
        ("Late stacking", (-0.067, False), (0.006, False), None),
        ("GNN-only, GCN", (0.030, False), (0.024, False), (0.086, True)),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    n = len(rows)
    for i, (name, *vals) in enumerate(rows):
        y = n - 1 - i
        ax.axhline(y, color="#F0F0F0", lw=5, zorder=0)
        for k, (key, v) in zip((-0.2, 0, 0.2), zip(COHORT, vals)):
            if v is None:
                continue
            val, sig = v
            ax.scatter(val, y + k * 0.8, s=26, zorder=3, edgecolor=COHORT[key],
                       facecolor=COHORT[key] if sig else "white", linewidth=1.2)
    ax.axvline(0, color=GREY, lw=0.9, ls="--", zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ recall (MES-Graph minus baseline)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=COHORT[k], label=COHORT_NAME[k]) for k in COHORT]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=GREY, label="p ≥ 0,05"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.35, -0.16), ncol=2, fontsize=7)
    save(fig, "fig_paired.pdf")


def fig_imbalance():
    names = ["none", "oversampling", "SMOTE", "undersampling", "class weight", "focal loss", "threshold tuning"]
    data = {
        "mmist": [0.000, 0.400, 0.394, 0.612, 0.667, 0.000, 0.327],
        "upenn": [0.512, 0.585, 0.522, 0.577, 0.600, 0.478, 0.540],
        "odir": [0.330, 0.671, np.nan, 0.640, 0.699, np.nan, 0.576],
    }
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    y = np.arange(len(names))[::-1]
    for key, off in zip(data, (-0.22, 0, 0.22)):
        v = np.array(data[key])
        ax.hlines(y + off, 0, np.nan_to_num(v), color=COHORT[key], lw=1.6, alpha=0.9)
        ax.scatter(v, y + off, s=20, color=COHORT[key], zorder=3, label=COHORT_NAME[key])
        for yy, vv in zip(y + off, v):
            if not np.isnan(vv):
                ax.text(vv + 0.015, yy, comma(vv), va="center", fontsize=6, color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 0.85)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Recall (positive class)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=7)
    save(fig, "fig_imbalance.pdf")


def fig_weighting():
    schemes = ["Naive", "MES", "Correlation-aware", "Hybrid"]
    auroc = {
        "mmist": [0.670, 0.739, 0.775, 0.733],
        "upenn": [0.686, 0.717, 0.712, 0.716],
        "odir": [0.710, 0.718, 0.714, 0.717],
    }
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = np.arange(len(schemes))
    for key in auroc:
        ax.plot(x, auroc[key], marker="o", ms=4.5, lw=1.6, color=COHORT[key], label=COHORT_NAME[key])
        ax.text(x[-1] + 0.08, auroc[key][-1], comma(auroc[key][-1]), va="center", fontsize=6.5, color=COHORT[key])
    ax.set_xticks(x)
    ax.set_xticklabels(schemes)
    ax.set_xlim(-0.2, 3.5)
    ax.set_ylabel("AUROC")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=3, fontsize=7)
    save(fig, "fig_weighting.pdf")


def fig_fit():
    pts = {"mmist": (28.3, 0.479), "upenn": (64.2, 0.065), "odir": (86.7, 0.115)}
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    xs = [p[0] for p in pts.values()]
    ys = [p[1] for p in pts.values()]
    ax.plot(xs, ys, color="#CCCCCC", lw=1, zorder=1)
    for key, (cx, cy) in pts.items():
        ax.scatter(cx, cy, s=48, color=COHORT[key], zorder=3)
        ax.text(cx + 2.2, cy + 0.015, f"{COHORT_NAME[key]}  (+{comma(cy)})", fontsize=7, color=COHORT[key])
    ax.set_xlim(20, 105)
    ax.set_ylim(0, 0.56)
    ax.set_xlabel("Complete patients (%)")
    ax.set_ylabel("Δ recall over XGBoost")
    save(fig, "fig_fit.pdf")


def fig_sweep(task, name, title_key):
    s = pd.read_csv(ROOT / "results_sweep" / "summary_sweep.csv", header=[0, 1, 2], index_col=[0, 1, 2])
    d = s[("auroc", "mean", "")] if ("auroc", "mean", "") in s.columns else s.iloc[:, 0]
    d = d.reset_index()
    d.columns = ["task", "rate", "method", "auroc"]
    d = d[d.task == task]
    order = [
        ("mes_graph_hybrid", "MES-Graph", BLUE, "-", "o", 2.2),
        ("xgboost", "XGBoost", NAVY, "-", "s", 1.4),
        ("muse_style", "MUSE-style", AMBER, "--", "^", 1.4),
        ("m3care_style", "M3Care-style", "#C9731A", "--", "v", 1.4),
        ("moddrop", "ModDrop-style", GREY, ":", "D", 1.4),
        ("transformer_masking", "Transformer, masking", LIGHT, ":", "P", 1.6),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for m, label, color, ls, mk, lw in order:
        g = d[d.method == m].sort_values("rate")
        ax.plot(g.rate * 100, g.auroc, ls=ls, marker=mk, ms=4, lw=lw, color=color, label=label)
    ax.set_title(title_key, loc="left", fontsize=8, color="#222222")
    ax.set_xlabel("Injected missing rate (%)")
    ax.set_ylabel("AUROC")
    ax.set_xticks([0, 20, 40, 60])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.5)
    save(fig, name)


if __name__ == "__main__":
    fig_paired()
    fig_imbalance()
    fig_weighting()
    fig_fit()
    fig_sweep("upenn-gbm", "fig_sweep_upenn.pdf", "UPenn-GBM")
    fig_sweep("odir-5k-binary", "fig_sweep_odir.pdf", "ODIR-5K")
    print("done")
