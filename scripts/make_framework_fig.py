# membuat framework.pdf (Fig. 1): teks serif, tanpa bold, hanya palette paper
# lebar halaman 7.16 in, jadi canvas 10 in dan font diatur mendekati 8 pt saat dicetak

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "figures" / "framework.pdf"

BLUE, NAVY, LIGHT, AMBER, GREY = "#2B4FD6", "#1B2D57", "#9EC5F8", "#E8A33A", "#8A8A8A"
FILL_BLUE, FILL_AMBER = "#DCE9FB", "#F8E3BC"

W, H = 10.0, 4.3
ASPECT = W / H

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    }
)


def dot(xy, r, **kw):
    return Ellipse(xy, width=2 * r, height=2 * r * ASPECT, **kw)


def box(ax, x, y, w, h, text, fc="#FFFFFF", ec=NAVY, lw=1.0, fs=11, tc=NAVY, ls="-"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.008",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=3,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tc,
        zorder=4,
        linespacing=1.3,
    )


def arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.1):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            color=color,
            linewidth=lw,
            zorder=5,
            shrinkA=0,
            shrinkB=0,
        )
    )


def line(ax, xs, ys, color=NAVY, lw=1.1):
    ax.plot(xs, ys, color=color, lw=lw, zorder=4, solid_capstyle="butt")


def main():
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # container panel dengan caption di bawah
    panels = [
        (0.008, 0.292, "(a) Per-fold modality encoding"),
        (0.312, 0.318, "(b) Availability-aware patient graph"),
        (0.642, 0.350, "(c) Graph correction of XGBoost"),
    ]
    for x, w, cap in panels:
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.12),
                w,
                0.78,
                boxstyle="round,pad=0,rounding_size=0.01",
                facecolor="#FFFFFF",
                edgecolor=GREY,
                linewidth=0.9,
                zorder=1,
            )
        )
        ax.text(x + w / 2, 0.05, cap, ha="center", va="center", fontsize=12, color=NAVY)

    # ---------------- panel (a) ----------------
    mods = ["Clinical", "Genomic", "Imaging", "Fundus"]
    ys = [0.70, 0.55, 0.40, 0.25]
    for m, y in zip(mods, ys):
        box(ax, 0.020, y, 0.088, 0.115, m, fs=11.5)
        arrow(ax, 0.108, y + 0.0575, 0.126, y + 0.0575)
    box(
        ax,
        0.128,
        0.25,
        0.078,
        0.565,
        "Encoder\n" + r"$\psi_m$" + "\n\n(Eq. 1)\n+ PLS",
        fc=FILL_BLUE,
        fs=11.5,
    )
    arrow(ax, 0.206, 0.735, 0.222, 0.735)
    box(ax, 0.224, 0.66, 0.058, 0.15, r"$\mathbf{z}_i^m$", fc=FILL_BLUE, fs=14)
    ax.text(0.253, 0.585, r"mask $\mathbf{a}_i$", ha="center", fontsize=11, color=NAVY)
    grid = [[1, 1, 1, 1], [1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0]]
    gx0, gy0, cw, ch, gap = 0.2255, 0.255, 0.0115, 0.043, 0.0025
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            ax.add_patch(
                Rectangle(
                    (gx0 + c * (cw + gap), gy0 + (4 - r) * (ch * 0.62 + 0.004)),
                    cw,
                    ch * 0.62,
                    facecolor=BLUE if v else "#FFFFFF",
                    edgecolor=NAVY if v else GREY,
                    linewidth=0.7,
                    zorder=4,
                )
            )
    ax.text(
        0.154,
        0.17,
        "fitted on the fit set only;\nmissing modality: z = 0, masked",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
        linespacing=1.25,
    )

    # penghubung dari (a) ke (c)
    line(ax, [0.253, 0.253, 0.7475], [0.81, 0.965, 0.965])
    arrow(ax, 0.7475, 0.965, 0.7475, 0.832)
    ax.text(
        0.50,
        0.965,
        r"$[\mathbf{z}_i \Vert \mathbf{a}_i]$",
        ha="center",
        va="center",
        fontsize=12,
        color=NAVY,
        bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=2),
        zorder=6,
    )
    arrow(ax, 0.284, 0.735, 0.326, 0.815)

    # ---------------- panel (b) ----------------
    bx, bw = 0.328, 0.294
    box(
        ax,
        bx,
        0.765,
        bw,
        0.11,
        r"Shared modalities $\mathcal{M}_{ij}=\{m: a_i^m=a_j^m=1\}$",
        fs=10.5,
    )
    ax.add_patch(
        FancyBboxPatch(
            (bx, 0.535),
            bw,
            0.21,
            boxstyle="round,pad=0,rounding_size=0.008",
            facecolor=FILL_BLUE,
            edgecolor=NAVY,
            linewidth=1.0,
            zorder=3,
        )
    )
    ax.text(
        bx + bw / 2,
        0.685,
        r"$e_{ij}=\sum_{m\in\mathcal{M}_{ij}} w_m\cos(\mathbf{z}_i^m,\mathbf{z}_j^m)$",
        ha="center",
        va="center",
        fontsize=11,
        color=NAVY,
        zorder=4,
    )
    ax.text(
        bx + bw / 2,
        0.615,
        r"Supervised-MES: PLS and OOF $\mathrm{AUROC}^2$",
        ha="center",
        va="center",
        fontsize=10.5,
        color=NAVY,
        zorder=4,
    )
    ax.text(
        bx + bw / 2,
        0.565,
        r"ablation: unsupervised MES + corr. ($\lambda=0.5$)",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
        zorder=4,
    )
    box(
        ax,
        bx,
        0.43,
        bw,
        0.085,
        r"Inductive top-$k$ from the fit pool, $k=10$ (Eq. 3)",
        fs=10.5,
    )

    ax.add_patch(
        FancyBboxPatch(
            (bx, 0.145),
            bw,
            0.265,
            boxstyle="round,pad=0,rounding_size=0.008",
            facecolor="#FFFFFF",
            edgecolor=GREY,
            linewidth=0.9,
            linestyle="--",
            zorder=2,
        )
    )
    fit = [
        (0.350, 0.335),
        (0.400, 0.370),
        (0.428, 0.270),
        (0.358, 0.215),
        (0.420, 0.185),
        (0.462, 0.335),
        (0.395, 0.165),
    ]
    test = (0.512, 0.265)
    for i, j in [
        (0, 1),
        (0, 3),
        (1, 2),
        (1, 5),
        (2, 3),
        (2, 4),
        (3, 6),
        (4, 6),
        (2, 5),
    ]:
        line(ax, [fit[i][0], fit[j][0]], [fit[i][1], fit[j][1]], color=GREY, lw=0.9)
    for i in [1, 2, 4, 5]:
        arrow(ax, fit[i][0], fit[i][1], test[0] - 0.011, test[1], color=BLUE, lw=1.0)
    for px, py in fit:
        ax.add_patch(dot((px, py), 0.0085, facecolor=BLUE, edgecolor="none", zorder=5))
    ax.add_patch(
        dot(test, 0.0115, facecolor=AMBER, edgecolor=NAVY, linewidth=0.7, zorder=6)
    )
    ax.text(
        0.578,
        0.325,
        "patient graph\n" + r"$\rho=k/(|\mathcal{P}|-1)$",
        ha="center",
        va="center",
        fontsize=9.5,
        color=NAVY,
        linespacing=1.3,
    )
    ax.add_patch(
        dot((0.548, 0.205), 0.0045, facecolor=BLUE, edgecolor="none", zorder=5)
    )
    ax.text(0.558, 0.205, "fit pool", va="center", fontsize=9, color=NAVY)
    ax.add_patch(
        dot((0.548, 0.168), 0.0045, facecolor=AMBER, edgecolor="none", zorder=5)
    )
    ax.text(0.558, 0.168, "val / test", va="center", fontsize=9, color=NAVY)

    line(ax, [0.622, 0.633, 0.633], [0.28, 0.28, 0.40])
    arrow(ax, 0.633, 0.40, 0.655, 0.40)

    # ---------------- panel (c) ----------------
    cx, cw2 = 0.655, 0.200
    box(
        ax,
        cx,
        0.655,
        cw2,
        0.175,
        "Class-weighted XGBoost\n" + r"logit $\ell_i$ (out-of-fold)",
        fc=FILL_AMBER,
        ec=AMBER,
        lw=1.2,
        fs=10.5,
    )
    box(
        ax,
        cx,
        0.305,
        cw2,
        0.195,
        "2-layer gated GCN on A\n"
        + r"$\delta_i=\mathbf{w}^\top\mathbf{u}_i+b$ (Eq. 5)"
        + "\n"
        + r"ego-neighbor gate $\alpha_i$",
        fc=FILL_BLUE,
        lw=1.1,
        fs=10.5,
    )
    box(
        ax,
        cx,
        0.145,
        cw2,
        0.135,
        "class-weighted BCE (Eq. 6)\n"
        + r"$\beta=n^-/n^+$"
        + "\nor logit adj. / avail.-strat.",
        ec=GREY,
        lw=0.9,
        ls="--",
        fs=9.5,
        tc=GREY,
    )

    px, py = 0.893, 0.565
    ax.add_patch(
        dot(
            (px, py),
            0.0165,
            facecolor="#FFFFFF",
            edgecolor=NAVY,
            linewidth=1.2,
            zorder=5,
        )
    )
    ax.text(px, py, "+", ha="center", va="center", fontsize=16, color=NAVY, zorder=6)
    line(ax, [cx + cw2, px], [0.7425, 0.7425])
    arrow(ax, px, 0.7425, px, py + 0.0165 * ASPECT + 0.004)
    ax.text(px + 0.010, 0.665, r"$\ell_i$", fontsize=12, color=NAVY)
    line(ax, [cx + cw2, px], [0.40, 0.40])
    arrow(ax, px, 0.40, px, py - 0.0165 * ASPECT - 0.004)
    ax.text(px + 0.010, 0.455, r"$\delta_i$", fontsize=12, color=NAVY)

    arrow(ax, px + 0.0175, py, 0.917, py)
    box(
        ax,
        0.919,
        0.475,
        0.066,
        0.18,
        r"$\hat{y}_i=$" + "\n" + r"$\sigma(\ell_i+\delta_i)$",
        fc=NAVY,
        ec=NAVY,
        fs=10.5,
        tc="#FFFFFF",
    )
    ax.text(
        0.935,
        0.30,
        "the graph adds a\ngated correction\n" + r"$\delta_i$ to the logit",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
        linespacing=1.3,
    )

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(PDF_PATH, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {PDF_PATH}")


if __name__ == "__main__":
    main()
