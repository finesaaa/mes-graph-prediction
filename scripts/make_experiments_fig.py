# membuat experiments.pdf (Fig. 2): workflow empat kolom terbuka, teks serif, hanya
# palette paper
# koordinat dalam inci

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "figures" / "experiments.pdf"

BLUE, NAVY, LIGHT, AMBER, GREY = "#2B4FD6", "#1B2D57", "#9EC5F8", "#E8A33A", "#8A8A8A"
PALE = "#DCE9FB"
W, H = 10.0, 3.0
COL_W, STEP, X0 = 2.30, 2.55, 0.03

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    }
)


def txt(ax, x, y, s, fs=10.5, c=NAVY, ha="left", va="center", style="normal", ls=1.3):
    ax.text(
        x,
        y,
        s,
        fontsize=fs,
        color=c,
        ha=ha,
        va=va,
        style=style,
        linespacing=ls,
        zorder=5,
    )


def seg(ax, xs, ys, c=GREY, lw=0.8, ls="-"):
    ax.plot(xs, ys, color=c, lw=lw, linestyle=ls, zorder=3, solid_capstyle="butt")


def header(ax, i, title):
    x0 = X0 + i * STEP
    ax.add_patch(
        Circle((x0 + 0.13, 2.80), 0.125, facecolor=NAVY, edgecolor="none", zorder=4)
    )
    ax.text(
        x0 + 0.13,
        2.80,
        str(i + 1),
        color="#FFFFFF",
        fontsize=11,
        ha="center",
        va="center",
        zorder=5,
    )
    txt(ax, x0 + 0.34, 2.80, title, fs=13.5)
    seg(ax, [x0, x0 + COL_W], [2.58, 2.58], c=NAVY, lw=0.9)
    return x0


def col_cohorts(ax):
    x0 = header(ax, 0, "Cohorts")
    data = [
        ("MMIST-ccRCC", "580 patients", [100, 100, 73.1, 38.1]),
        ("UPenn-GBM", "606 patients", [100, 100, 87.0, 84.2, 77.9]),
        ("ODIR-5K", "3,500 patients", [100, 91.4, 91.3]),
    ]
    top = 2.40
    for name, n, av in data:
        txt(ax, x0, top - 0.10, name, fs=10.5)
        txt(ax, x0, top - 0.32, n, fs=9.5, c=GREY)
        bx, bw, bh, st = x0 + 1.12, 1.15, 0.075, 0.105
        for k, a in enumerate(av):
            y = top - 0.06 - k * st
            ax.add_patch(
                Rectangle(
                    (bx, y - bh), bw, bh, facecolor=PALE, edgecolor="none", zorder=3
                )
            )
            ax.add_patch(
                Rectangle(
                    (bx, y - bh),
                    bw * a / 100,
                    bh,
                    facecolor=BLUE,
                    edgecolor="none",
                    zorder=4,
                )
            )
        top -= 0.76
    txt(
        ax,
        x0,
        0.12,
        "bars: modality availability\nlabel-leaking keywords removed",
        fs=9,
        c=GREY,
        ls=1.25,
    )


def col_split(ax):
    x0 = header(ax, 1, "Patient-level split")
    bw, bh, y = 0.40, 0.30, 1.88
    for k in range(5):
        test = k == 3
        ax.add_patch(
            Rectangle(
                (x0 + 0.05 + k * bw, y),
                bw,
                bh,
                facecolor=AMBER if test else LIGHT,
                edgecolor=NAVY,
                lw=0.9,
                zorder=4,
            )
        )
    txt(
        ax, x0 + 0.05 + 1.6 + bw / 2, y + bh + 0.14, "test", fs=9.5, ha="center", c=GREY
    )
    txt(
        ax,
        x0 + 0.05 + 0.8,
        y + bh + 0.14,
        "training folds",
        fs=9.5,
        ha="center",
        c=GREY,
    )
    zx0, zx1, zy = x0 + 0.05, x0 + 0.05 + 1.6, 1.12
    seg(ax, [zx0, zx0], [y, zy + 0.2], ls=(0, (2, 2)))
    seg(ax, [zx1, zx1], [y, zy + 0.2], ls=(0, (2, 2)))
    fit_w = 1.6 * 0.8
    ax.add_patch(
        Rectangle(
            (zx0, zy), fit_w, 0.2, facecolor=LIGHT, edgecolor=NAVY, lw=0.9, zorder=4
        )
    )
    ax.add_patch(
        Rectangle(
            (zx0 + fit_w, zy),
            1.6 - fit_w,
            0.2,
            facecolor="#FFFFFF",
            edgecolor=NAVY,
            lw=0.9,
            hatch="////",
            zorder=4,
        )
    )
    txt(ax, zx0 + fit_w / 2, zy - 0.15, "fit set, 80%", fs=9.5, ha="center", c=GREY)
    txt(ax, zx0 + fit_w + 0.16, zy - 0.15, "val., 20%", fs=9.5, ha="center", c=GREY)
    txt(ax, x0 + 0.05, 0.40, "3 seeds × 5 folds", fs=11)
    txt(ax, x0 + 0.05, 0.15, "= 15 paired splits", fs=11)


def col_models(ax):
    x0 = header(ax, 2, "Models")
    ax.add_patch(
        Rectangle(
            (x0, 2.02),
            1.55,
            0.36,
            facecolor="#FFFFFF",
            edgecolor=AMBER,
            lw=1.6,
            zorder=4,
        )
    )
    txt(ax, x0 + 0.775, 2.20, "MES-Graph (proposed)", fs=10.5, ha="center")
    sp = x0 + 0.12
    seg(ax, [sp, sp], [2.02, 0.30], c=NAVY, lw=0.9)
    rows = [
        (1.62, "baselines", "fusion, XGBoost, GNNs"),
        (1.07, "missing-modality methods", "ModDrop, M3Care, MUSE"),
        (0.52, "ablations", "edge weighting, imbalance,\nmissing-modality handling"),
    ]
    for y, lab, val in rows:
        seg(ax, [sp, sp + 0.18], [y, y], c=NAVY, lw=0.9)
        txt(ax, sp + 0.28, y + 0.14, lab, fs=9.5, c=GREY, style="italic")
        txt(
            ax,
            sp + 0.28,
            y - 0.10 if "\n" not in val else y - 0.17,
            val,
            fs=10.5,
            ls=1.2,
        )


def col_eval(ax):
    x0 = header(ax, 3, "Evaluation")
    rows = [
        ("metrics", "AUROC, AUPRC, recall, F1"),
        ("thresholds", "0.5 and validation-tuned"),
        ("graph quality", "edge homophily vs. random graph"),
        ("statistics", "paired Wilcoxon, 15 splits"),
        ("stress tests", "0 to 60% missingness, CPU cost"),
    ]
    y = 2.32
    for k, (lab, val) in enumerate(rows):
        txt(ax, x0 + 0.02, y + 0.07, lab, fs=9.5, c=GREY, style="italic")
        txt(ax, x0 + 0.02, y - 0.12, val, fs=10.5)
        if k < len(rows) - 1:
            seg(ax, [x0, x0 + COL_W], [y - 0.28, y - 0.28], c=GREY, lw=0.5)
        y -= 0.52


def main():
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    col_cohorts(ax)
    col_split(ax)
    col_models(ax)
    col_eval(ax)
    for i in range(3):
        xa = X0 + i * STEP + COL_W + 0.03
        ax.add_patch(
            FancyArrowPatch(
                (xa, 2.80),
                (xa + 0.19, 2.80),
                arrowstyle="-|>,head_length=5,head_width=3",
                color=NAVY,
                linewidth=1.1,
                zorder=4,
                shrinkA=0,
                shrinkB=0,
            )
        )
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig(PDF_PATH, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {PDF_PATH}")


if __name__ == "__main__":
    main()
