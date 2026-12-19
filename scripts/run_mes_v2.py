# Experiment 1: Supervised / AUROC-Weighted MES-v2 + Ego-Neighbor Gated Residual GNN
# Evaluates across all 3 cohorts (mmist-ccrcc, upenn-gbm, odir-5k-binary without keywords)
# on identical 3-seed x 5-fold patient-level splits.
#
# Usage:
#   export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#   .venv/bin/python scripts/run_mes_v2.py

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import wilcoxon
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from mesgraph import config
config.USE_ODIR_KEYWORDS = False  # MUST be set before importing mesgraph.data
from mesgraph.baselines import _base_xgb_logit, graph_correction, val_threshold
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.graph import EPS, PatientGraph, _cosine, build_graph, edge_homophily, knn_graph
from mesgraph.models import GraphEncoder
from mesgraph.pipelines import early_fusion
from mesgraph.training import predict_torch, to_batch, train_torch

import os

# MESGRAPH_SEEDS="3,4,5" runs on fresh seeds; MESGRAPH_OUT sets the output folder
if os.environ.get("MESGRAPH_SEEDS"):
    config.SEEDS = [int(s) for s in os.environ["MESGRAPH_SEEDS"].split(",")]
OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/v2")
OUT.mkdir(exist_ok=True)
TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]


def build_supervised_mes_graph(ff, y, pool_idx, k=10, use_pls=True, n_comp=4):
    """Leak-free supervised MES graph:
    1) Computes 5-fold inner OOF AUROC per modality on pool_idx -> w_m = max(0, auroc - 0.5)^2 + eps
    2) Optionally projects each modality via PLSRegression fitted ONLY on pool_idx observed rows
    3) Computes availability-aware cosine similarity strictly on shared modalities M_ij
    """
    n, M = ff.A.shape
    y_arr = np.asarray(y, dtype=int)
    w_mod = np.zeros(M, dtype=np.float64)
    proj_Z = {}

    for idx_m, m in enumerate(ff.names):
        rows = pool_idx[ff.A[pool_idx, idx_m] == 1]
        Xm_pool = ff.Z[m][rows].astype(np.float64)
        ym_pool = y_arr[rows]
        if len(rows) < 10 or len(np.unique(ym_pool)) < 2:
            w_mod[idx_m] = 1e-4
            proj_Z[m] = ff.Z[m].astype(np.float32)
            continue

        # Inner 5-fold OOF AUROC on fit pool only
        n_splits = min(5, int(np.bincount(ym_pool).min()))
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            oof = np.zeros(len(rows), dtype=np.float64)
            for tr, te in skf.split(Xm_pool, ym_pool):
                clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")
                clf.fit(Xm_pool[tr], ym_pool[tr])
                oof[te] = clf.predict_proba(Xm_pool[te])[:, 1]
            auc_m = float(roc_auc_score(ym_pool, oof))
        else:
            auc_m = 0.5
        w_mod[idx_m] = max(0.0, auc_m - 0.5) ** 2 + 1e-4

        if use_pls:
            nc = max(1, min(n_comp, Xm_pool.shape[1], len(rows) - 1))
            pls = PLSRegression(n_components=nc, scale=True)
            pls.fit(Xm_pool, ym_pool.astype(np.float64))
            Zp = pls.transform(ff.Z[m].astype(np.float64))
            # Zero-out missing rows cleanly
            Zp[ff.A[:, idx_m] == 0] = 0.0
            # Standardize using pool observed stats
            mu = Zp[rows].mean(axis=0, keepdims=True)
            sd = Zp[rows].std(axis=0, keepdims=True) + EPS
            Zp = (Zp - mu) / sd
            Zp[ff.A[:, idx_m] == 0] = 0.0
            proj_Z[m] = Zp.astype(np.float32)
        else:
            proj_Z[m] = ff.Z[m].astype(np.float32)

    num = np.zeros((n, n), dtype=np.float32)
    denom = np.zeros((n, n), dtype=np.float32)
    count = np.zeros((n, n), dtype=np.float32)
    for idx_m, m in enumerate(ff.names):
        a = ff.A[:, idx_m].astype(np.float32)
        shared = np.outer(a, a)
        s = _cosine(proj_Z[m]) * shared
        num += float(w_mod[idx_m]) * s
        denom += float(w_mod[idx_m]) * shared
        count += shared

    E = num / np.maximum(denom, EPS)
    E[count == 0] = -np.inf
    edge_index, edge_weight = knn_graph(E, pool_idx, k)
    return PatientGraph(edge_index, edge_weight, E, np.asarray(pool_idx)), w_mod


class GatedResidualGNN(nn.Module):
    """Ego-Neighbor Gated Residual GNN (MES-Graph v2):
    Adapts per-node trust between ego features and graph neighborhood,
    scaled by a learnable residual factor gamma so strong XGBoost logits are preserved.
    """

    def __init__(self, in_dim, mask_dim, out_dim, conv="gcn", hidden=32, dropout=0.5):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.gnn = GraphEncoder(hidden, hidden, conv=conv, layers=2, dropout=dropout)
        self.gate = nn.Linear(2 * hidden + mask_dim, hidden)
        self.head = nn.Linear(hidden, out_dim)
        self.gamma = nn.Parameter(torch.tensor(0.2))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, batch):
        h0 = self.inp(batch["x"])
        g = self.gnn(h0, batch["edge_index"], batch["edge_weight"])
        alpha = torch.sigmoid(self.gate(torch.cat([h0, g, batch["mask"].float()], dim=1)))
        u = alpha * g + (1.0 - alpha) * h0
        return batch["base_logit"] + self.gamma * self.head(u)


def eval_metrics(ctx, prob):
    y_te = np.asarray(ctx.y[ctx.test_idx], dtype=int)
    p_te = np.asarray(prob, dtype=float)[ctx.test_idx]
    thr = val_threshold(ctx, prob)
    pred_05 = (p_te >= 0.5).astype(int)
    pred_t = (p_te >= thr).astype(int)
    return {
        "auroc": float(roc_auc_score(y_te, p_te)),
        "auprc": float(average_precision_score(y_te, p_te)),
        "recall_05": float(recall_score(y_te, pred_05, zero_division=0)),
        "f1_05": float(f1_score(y_te, pred_05, average="macro", zero_division=0)),
        "bacc_05": float(balanced_accuracy_score(y_te, pred_05)),
        "recall_tuned": float(recall_score(y_te, pred_t, zero_division=0)),
        "f1_tuned": float(f1_score(y_te, pred_t, average="macro", zero_division=0)),
        "bacc_tuned": float(balanced_accuracy_score(y_te, pred_t)),
    }


def main():
    config.USE_ODIR_KEYWORDS = False
    all_rows = []
    hom_rows = []

    for task in TASKS:
        t0 = time.time()
        data = load_task(task)
        print(f"\n=== Running MES-v2 on {task} (n={data.n}) ===", flush=True)

        xgb_cw = early_fusion(model="xgb", imbalance="class_weight")
        orig_mes = graph_correction("hybrid", base="xgb")

        for ctx in iterate_folds(data, seeds=config.SEEDS):
            # 1. Graph homophily comparison on test nodes
            g_naive = build_graph(ctx.ff, ctx.y, ctx.fit_idx, scheme="naive", k=config.KNN_K)
            g_hyb = ctx.graph("hybrid")
            g_auroc, w_auroc = build_supervised_mes_graph(ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=False)
            g_sup, w_sup = build_supervised_mes_graph(ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=True, n_comp=4)

            for gname, gobj in [("naive", g_naive), ("mes_hybrid", g_hyb), ("auroc_mes", g_auroc), ("sup_mes", g_sup)]:
                hom_rows.append(
                    dict(
                        task=task,
                        seed=ctx.seed,
                        fold=ctx.fold,
                        graph=gname,
                        homophily_all=edge_homophily(gobj.edge_index, ctx.y),
                        homophily_test=edge_homophily(gobj.edge_index, ctx.y, target_nodes=ctx.test_idx),
                    )
                )

            # 2. Models
            base_logit = _base_xgb_logit(ctx, base="xgb")

            # (a) XGBoost baseline
            p_xgb = xgb_cw(ctx)["prob"]
            all_rows.append(dict(task=task, method="xgb_cw", seed=ctx.seed, fold=ctx.fold, **eval_metrics(ctx, p_xgb)))

            # (b) Original MES-Graph (hybrid + ResidualGNN + class_weight)
            p_orig = orig_mes(ctx)["prob"]
            all_rows.append(dict(task=task, method="mes_orig", seed=ctx.seed, fold=ctx.fold, **eval_metrics(ctx, p_orig)))

            # (c) MES-v2 (Sup-MES + GatedResidualGNN + class_weight)
            batch_sup = to_batch(ctx.ff, g_sup, base_logit=base_logit)
            net_cw = GatedResidualGNN(batch_sup["x"].shape[1], batch_sup["mask"].shape[1], ctx.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT)
            net_cw = train_torch(net_cw, batch_sup, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed)
            p_v2_cw = predict_torch(net_cw, batch_sup)
            all_rows.append(dict(task=task, method="mes_v2_sup_cw", seed=ctx.seed, fold=ctx.fold, **eval_metrics(ctx, p_v2_cw)))

            # (d) MES-v2 Calibrated (Sup-MES + GatedResidualGNN + standard BCE preserving calibration)
            net_bce = GatedResidualGNN(batch_sup["x"].shape[1], batch_sup["mask"].shape[1], ctx.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT)
            net_bce = train_torch(net_bce, batch_sup, ctx.y, ctx.fit_idx, ctx.val_idx, "none", seed=ctx.seed)
            p_v2_bce = predict_torch(net_bce, batch_sup)
            all_rows.append(dict(task=task, method="mes_v2_sup_bce", seed=ctx.seed, fold=ctx.fold, **eval_metrics(ctx, p_v2_bce)))

            # (e) Pure Sup-MES Graph (GNN-only on Sup-MES, no XGBoost, to verify graph quality directly)
            batch_sup_nb = to_batch(ctx.ff, g_sup, base_logit=np.zeros_like(base_logit))
            net_pure = GatedResidualGNN(batch_sup_nb["x"].shape[1], batch_sup_nb["mask"].shape[1], ctx.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT)
            net_pure = train_torch(net_pure, batch_sup_nb, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed)
            p_pure = predict_torch(net_pure, batch_sup_nb)
            all_rows.append(dict(task=task, method="sup_mes_gnn_only", seed=ctx.seed, fold=ctx.fold, **eval_metrics(ctx, p_pure)))

        print(f"Finished {task} in {time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(all_rows)
    df_hom = pd.DataFrame(hom_rows)
    df.to_csv(OUT / "mes_v2_results.csv", index=False)
    df_hom.to_csv(OUT / "mes_v2_homophily.csv", index=False)

    print("\n=== EDGE HOMOPHILY (Mean over 15 splits) ===")
    print(df_hom.groupby(["task", "graph"])[["homophily_all", "homophily_test"]].mean().round(4))

    print("\n=== PERFORMANCE SUMMARY (Mean over 15 splits) ===")
    cols = ["auroc", "auprc", "bacc_tuned", "f1_tuned", "recall_05", "recall_tuned"]
    print(df.groupby(["task", "method"])[cols].mean().round(4))

    print("\n=== PAIRED WILCOXON vs xgb_cw (AUROC) ===")
    for task in TASKS:
        sub = df[df["task"] == task]
        base = sub[sub["method"] == "xgb_cw"].sort_values(["seed", "fold"])["auroc"].values
        for m in ["mes_orig", "mes_v2_sup_cw", "mes_v2_sup_bce", "sup_mes_gnn_only"]:
            cur = sub[sub["method"] == m].sort_values(["seed", "fold"])["auroc"].values
            diff = cur - base
            try:
                p = wilcoxon(cur, base).pvalue
            except Exception:
                p = 1.0
            print(f"{task:15s} | {m:16s} | dAUROC={diff.mean():+.4f} | wins={(diff>0).sum():2d}/15 | p={p:.4f}")


if __name__ == "__main__":
    main()
