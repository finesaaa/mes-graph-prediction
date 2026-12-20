# diagnostik: di mana graph membantu atau merugikan pada MMIST-ccRCC?
# 1) edge homophily graph dari satu modality per kali, pada edge yang masuk ke test
# patient
# 2) edge homophily graph supervised menurut jumlah modality test patient
# 3) delta koreksi pada base logit, menurut kelas dan jumlah modality
# tanpa tuning: desain beku dengan expert base, sembilan seed
#
# jalankan:
#   MESGRAPH_SEEDS="0,1,2,3,4,5,6,7,8" MESGRAPH_OUT=results/negtransfer \
#     .venv/bin/python scripts/run_negative_transfer.py

import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

from mesgraph import config

config.USE_ODIR_KEYWORDS = False  # harus di-set sebelum mesgraph.data diimport

from run_nomask import stacked

from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.graph import knn_graph
from mesgraph.mes import (
    GatedResidualGNN,
    build_supervised_mes_graph,
    early_logit,
    expert_logits,
)
from mesgraph.training import to_batch, train_torch

OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/negtransfer")
OUT.mkdir(exist_ok=True)
TASK = os.environ.get("MESGRAPH_TASK", "mmist-ccrcc")


# cosine similarity satu modality pada patient yang mengamatinya
def modality_scores(ff, m_idx):
    Z = ff.Z[ff.names[m_idx]].astype(np.float64)
    a = ff.A[:, m_idx].astype(np.float64)
    norm = np.linalg.norm(Z, axis=1, keepdims=True)
    Zn = Z / np.maximum(norm, 1e-8)
    E = Zn @ Zn.T
    E[np.outer(a, a) == 0] = -np.inf
    return E


# per test patient: porsi neighbor dengan label sama dan porsi neighbor positif
def neighbor_stats(edge_index, y, nodes):
    src, dst = edge_index
    out = {}
    for t in nodes:
        nb = src[dst == t]
        if len(nb):
            out[t] = (
                float(np.mean(y[nb] == y[t])),
                float(np.mean(y[nb] == 1)),
                len(nb),
            )
    return out


def main():
    data = load_task(TASK)
    node_rows, mod_rows = [], []
    t0 = time.time()
    for ctx in iterate_folds(data, seeds=config.SEEDS):
        ff, y, fit, test = (
            ctx.ff,
            np.asarray(ctx.y, dtype=int),
            ctx.fit_idx,
            ctx.test_idx,
        )
        n_mod = ff.A.sum(axis=1)

        # graph per modality, edge yang masuk ke test patient
        for j, m in enumerate(ff.names):
            obs_fit = fit[ff.A[fit, j] == 1]
            if len(obs_fit) < 20:
                continue
            ei, _ = knn_graph(modality_scores(ff, j), obs_fit, config.KNN_K)
            stats = neighbor_stats(ei, y, [t for t in test if ff.A[t, j] == 1])
            prev = float(np.mean(y[obs_fit] == 1))
            for t, (same, pos, k) in stats.items():
                base = prev if y[t] == 1 else 1 - prev
                mod_rows.append(
                    dict(
                        seed=ctx.seed,
                        fold=ctx.fold,
                        modality=m,
                        label=int(y[t]),
                        same=same,
                        base=base,
                        pos_frac=pos,
                        prev=prev,
                    )
                )

        # graph supervised dan koreksinya
        graph, _ = build_supervised_mes_graph(
            ff, y, fit, k=config.KNN_K, use_pls=True, n_comp=4
        )
        experts = expert_logits(ctx, "xgb")
        early, _ = early_logit(ctx, "xgb")
        base = stacked(ctx, experts, early, True)
        batch = to_batch(ff, graph, base_logit=base)
        net = GatedResidualGNN(
            batch["x"].shape[1],
            batch["mask"].shape[1],
            ctx.out_dim,
            "gcn",
            config.HIDDEN_DIM,
            config.DROPOUT,
        )
        net = train_torch(
            net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed
        )
        net.eval()
        with torch.no_grad():
            final = net(batch)[:, 0].numpy()
        stats = neighbor_stats(graph.edge_index, y, test)
        prev = float(np.mean(y[fit] == 1))
        for t in test:
            same, pos, k = stats.get(t, (np.nan, np.nan, 0))
            node_rows.append(
                dict(
                    seed=ctx.seed,
                    fold=ctx.fold,
                    idx=int(t),
                    label=int(y[t]),
                    n_mod=int(n_mod[t]),
                    base=float(base[t]),
                    final=float(final[t]),
                    delta=float(final[t] - base[t]),
                    same=same,
                    pos_frac=pos,
                    prev=prev,
                )
            )
    print(f"finished in {time.time() - t0:.1f}s", flush=True)
    pd.DataFrame(node_rows).to_csv(OUT / "nodes.csv", index=False)
    pd.DataFrame(mod_rows).to_csv(OUT / "modality_homophily.csv", index=False)


if __name__ == "__main__":
    main()
