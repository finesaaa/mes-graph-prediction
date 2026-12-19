# Experiment 3: Publication-Ready Diagnostic Figures
# 1) paper/figures/fig_graph_viz.pdf:
#    3-panel subgraph visualization (80 stratified MMIST-ccRCC patients):
#    Naive Zero-Fill Graph vs. MES Hybrid Graph vs. Supervised-MES Graph.
#    Nodes colored by outcome (Died vs. Survived), shaped by modality completeness (2/3/4),
#    edges colored by homophily (same-label vs. opposite-label).
# 2) paper/figures/fig_ct_mnar_diag.pdf:
#    2-panel diagnostic explaining why CT doesn't help on MMIST-ccRCC:
#    (a) Per-modality predictive signal (unimodal OOF AUROC & mean |Pearson r|)
#    (b) Missing-Not-At-Random (MNAR): 12-month mortality rate by completeness (2 vs 3 vs 4 modalities)
#        and by CT/genomic availability.
#
# Usage:
#   export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#   .venv/bin/python scripts/make_diagnostic_plots.py

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from mesgraph import config
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.graph import build_graph, edge_homophily, modality_correlation
from run_mes_v2 import build_supervised_mes_graph

import os
COMMA = os.environ.get("FIG_COMMA") == "1"
DEC = lambda x: x.replace(".", ",") if COMMA else x
# folder output figure, bisa diganti lewat env FIG_OUT
FIG_DIR = (
    Path(os.environ["FIG_OUT"])
    if os.environ.get("FIG_OUT")
    else ROOT / "figures"
)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "pdf.fonttype": 42})
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_graph_viz(ctx):
    rng = np.random.default_rng(42)
    y = np.asarray(ctx.y, dtype=int)
    n_mod = ctx.ff.A.sum(axis=1).astype(int)

    # Pick a balanced-looking visual subset of 75 patients from fit+test:
    # include 25 died (positives) and 50 survived (negatives) so class structure is clearly visible
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    sel_pos = rng.choice(pos_idx, size=min(25, len(pos_idx)), replace=False)
    sel_neg = rng.choice(neg_idx, size=min(50, len(neg_idx)), replace=False)
    sub_nodes = np.concatenate([sel_pos, sel_neg])
    sub_set = set(sub_nodes.tolist())

    g_naive = build_graph(ctx.ff, ctx.y, ctx.fit_idx, scheme="naive", k=config.KNN_K)
    g_hyb = build_graph(ctx.ff, ctx.y, ctx.fit_idx, scheme="hybrid", lam=0.5, k=config.KNN_K)
    g_sup, _ = build_supervised_mes_graph(ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=True, n_comp=4)

    graphs = [
        ("Naive (zero-filled)", g_naive),
        ("Hybrid weights", g_hyb),
        ("Supervised weights", g_sup),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.0), dpi=300)
    marker_map = {2: "^", 3: "s", 4: "o"}

    for ax, (title, gobj) in zip(axes, graphs):
        G = nx.Graph()
        for u in sub_nodes:
            G.add_node(int(u))

        src, dst = gobj.edge_index
        hom_edges, het_edges = [], []
        for s, d in zip(src, dst):
            if int(s) in sub_set and int(d) in sub_set and s != d:
                G.add_edge(int(s), int(d))
                if y[s] == y[d]:
                    hom_edges.append((int(s), int(d)))
                else:
                    het_edges.append((int(s), int(d)))

        pos = nx.spring_layout(G, seed=42, k=0.45, iterations=60)
        # Draw edges: heterophilous in red, homophilous in light slate
        nx.draw_networkx_edges(G, pos, edgelist=hom_edges, ax=ax, edge_color="#B8B8B8", alpha=0.7, width=0.5)
        nx.draw_networkx_edges(G, pos, edgelist=het_edges, ax=ax, edge_color="#1B2D57", alpha=0.75, width=0.7, style="--")

        # Draw nodes by completeness marker & outcome color
        for m_cnt, mk in marker_map.items():
            for lbl, col in [(0, "#2B4FD6"), (1, "#E8A33A")]:
                nodelist = [int(u) for u in sub_nodes if n_mod[u] == m_cnt and y[u] == lbl]
                if nodelist:
                    nx.draw_networkx_nodes(
                        G, pos, nodelist=nodelist, ax=ax,
                        node_color=col, node_shape=mk,
                        node_size=26 if lbl == 1 else 16,
                        edgecolors="#333333", linewidths=0.3, alpha=0.95,
                    )

        h_full = edge_homophily(gobj.edge_index, y)
        sub_h = len(hom_edges) / max(len(hom_edges) + len(het_edges), 1)
        ax.set_title(DEC(f"{title}\nhomophily {h_full:.3f} (subgraph {sub_h:.3f})"), fontsize=8)
        ax.axis("off")

    legend_elems = [
        Line2D([0], [0], marker="o", color="w", label="survived", markerfacecolor="#2B4FD6", markeredgecolor="#333333", markersize=5.5),
        Line2D([0], [0], marker="o", color="w", label="died within 12 months", markerfacecolor="#E8A33A", markeredgecolor="#333333", markersize=6),
        Line2D([0], [0], marker="^", color="w", label="2 modalities", markerfacecolor="#8A8A8A", markersize=5.5),
        Line2D([0], [0], marker="s", color="w", label="3 modalities", markerfacecolor="#8A8A8A", markersize=5),
        Line2D([0], [0], marker="o", color="w", label="4 modalities", markerfacecolor="#8A8A8A", markersize=5.5),
        Line2D([0], [0], color="#B8B8B8", lw=1.2, label="edge, same label"),
        Line2D([0], [0], color="#1B2D57", lw=1.2, ls="--", label="edge, different label"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    out_path = FIG_DIR / "fig_graph_viz.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_ct_mnar_diag(data, ctx):
    y = np.asarray(data.y, dtype=int)
    A = ctx.ff.A
    n_mod = A.sum(axis=1).astype(int)

    # Panel A: Per-modality unimodal OOF AUROC (5-fold on observed patients) and availability
    mod_names = list(ctx.ff.names)
    aucs, avails, corrs = [], [], modality_correlation(ctx.ff, ctx.y, ctx.fit_idx)
    for k, m in enumerate(mod_names):
        obs = np.where(A[:, k] == 1)[0]
        Xm, ym = ctx.ff.Z[m][obs], y[obs]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        oof = np.zeros(len(obs))
        for tr, te in skf.split(Xm, ym):
            clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")
            clf.fit(Xm[tr], ym[tr])
            oof[te] = clf.predict_proba(Xm[te])[:, 1]
        aucs.append(float(roc_auc_score(ym, oof)))
        avails.append(100.0 * len(obs) / len(y))

    # Panel B: MNAR Mortality Rate by Modality Completeness & CT Status
    groups = [
        ("2 mod.", n_mod == 2),
        ("3 mod.", n_mod == 3),
        ("4 mod.\n(complete)", n_mod == 4),
        (DEC("CT missing\n(61.9%)"), A[:, mod_names.index("ct")] == 0),
        (DEC("CT observed\n(38.1%)"), A[:, mod_names.index("ct")] == 1),
    ]
    g_labels, g_rates, g_counts = [], [], []
    for lbl, mask in groups:
        g_labels.append(lbl)
        g_rates.append(100.0 * y[mask].mean())
        g_counts.append(int(mask.sum()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.9), dpi=300)

    # Plot Panel A
    x = np.arange(len(mod_names))
    colors = ["#2B4FD6"] * 4
    bars = ax1.bar(x, aucs, color=colors, width=0.55)
    ax1.axhline(0.5, color="#8A8A8A", linestyle="--", linewidth=0.9, label=DEC("chance (0.50)"))
    for b, auc, av in zip(bars, aucs, avails):
        ax1.text(b.get_x() + b.get_width() / 2, auc + 0.015, DEC(f"{auc:.3f}\n({av:.0f}% avail.)"), ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([{"clinical": "Clinical", "genomic": "Genomic", "wsi": "WSI", "ct": "CT"}.get(m, m) for m in mod_names], fontsize=8)
    ax1.set_ylim(0.4, 0.92)
    ax1.set_ylabel("Out-of-fold AUROC", fontsize=8)
    ax1.set_title("(a) Signal of each modality", fontsize=8.5, loc="left")
    ax1.legend(loc="upper right", fontsize=7.5, frameon=False)
    
    # Plot Panel B
    x2 = np.arange(len(g_labels))
    c2 = ["#2B4FD6"] * 3 + ["#9EC5F8"] * 2
    bars2 = ax2.bar(x2, g_rates, color=c2, width=0.5)
    for b, r, cnt in zip(bars2, g_rates, g_counts):
        ax2.text(b.get_x() + b.get_width() / 2, r + 0.6, DEC(f"{r:.1f}%\n(n={cnt})"), ha="center", va="bottom", fontsize=7.5)
    ax2.axvline(2.5, color="#B8B8B8", linestyle=":", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(g_labels, fontsize=7.5)
    ax2.set_ylim(0, 28)
    ax2.set_ylabel("12-month mortality (%)", fontsize=8)
    ax2.set_title("(b) Mortality by availability", fontsize=8.5, loc="left")
    
    if COMMA:
        from matplotlib.ticker import FuncFormatter
        ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    plt.tight_layout()
    out_path = FIG_DIR / "fig_ct_mnar_diag.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    config.USE_ODIR_KEYWORDS = False
    data = load_task("mmist-ccrcc")
    ctx = next(iterate_folds(data, seeds=[0]))
    make_graph_viz(ctx)
    make_ct_mnar_diag(data, ctx)


if __name__ == "__main__":
    main()
