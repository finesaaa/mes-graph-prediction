# experiment 1: MES-v2 supervised (bobot auroc) + ego-neighbor gated residual gnn
# evaluasi pada 3 cohort (mmist-ccrcc, upenn-gbm, odir-5k-binary tanpa keywords)
# pada split patient-level 3 seed x 5 fold yang sama
#
# jalankan:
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
from scipy.stats import wilcoxon

from mesgraph import config

config.USE_ODIR_KEYWORDS = False  # harus di-set sebelum mesgraph.data diimport
import os

from mesgraph.baselines import _base_xgb_logit, graph_correction
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.graph import (
    build_graph,
    edge_homophily,
)
from mesgraph.mes import GatedResidualGNN, build_supervised_mes_graph, eval_metrics
from mesgraph.pipelines import early_fusion
from mesgraph.training import predict_torch, to_batch, train_torch

# MESGRAPH_SEEDS="3,4,5" menjalankan seed baru; MESGRAPH_OUT mengatur folder output
if os.environ.get("MESGRAPH_SEEDS"):
    config.SEEDS = [int(s) for s in os.environ["MESGRAPH_SEEDS"].split(",")]
OUT = ROOT / os.environ.get("MESGRAPH_OUT", "results/v2")
OUT.mkdir(exist_ok=True)
TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]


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
            # 1. perbandingan graph homophily pada test node
            g_naive = build_graph(
                ctx.ff, ctx.y, ctx.fit_idx, scheme="naive", k=config.KNN_K
            )
            g_hyb = ctx.graph("hybrid")
            g_auroc, w_auroc = build_supervised_mes_graph(
                ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=False
            )
            g_sup, w_sup = build_supervised_mes_graph(
                ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=True, n_comp=4
            )

            for gname, gobj in [
                ("naive", g_naive),
                ("mes_hybrid", g_hyb),
                ("auroc_mes", g_auroc),
                ("sup_mes", g_sup),
            ]:
                hom_rows.append(
                    dict(
                        task=task,
                        seed=ctx.seed,
                        fold=ctx.fold,
                        graph=gname,
                        homophily_all=edge_homophily(gobj.edge_index, ctx.y),
                        homophily_test=edge_homophily(
                            gobj.edge_index, ctx.y, target_nodes=ctx.test_idx
                        ),
                    )
                )

            # 2. model
            base_logit = _base_xgb_logit(ctx, base="xgb")

            # (a) baseline xgboost
            p_xgb = xgb_cw(ctx)["prob"]
            all_rows.append(
                dict(
                    task=task,
                    method="xgb_cw",
                    seed=ctx.seed,
                    fold=ctx.fold,
                    **eval_metrics(ctx, p_xgb),
                )
            )

            # (b) MES-Graph asli (hybrid + ResidualGNN + class_weight)
            p_orig = orig_mes(ctx)["prob"]
            all_rows.append(
                dict(
                    task=task,
                    method="mes_orig",
                    seed=ctx.seed,
                    fold=ctx.fold,
                    **eval_metrics(ctx, p_orig),
                )
            )

            # (c) MES-v2 (Sup-MES + GatedResidualGNN + class_weight)
            batch_sup = to_batch(ctx.ff, g_sup, base_logit=base_logit)
            net_cw = GatedResidualGNN(
                batch_sup["x"].shape[1],
                batch_sup["mask"].shape[1],
                ctx.out_dim,
                "gcn",
                config.HIDDEN_DIM,
                config.DROPOUT,
            )
            net_cw = train_torch(
                net_cw,
                batch_sup,
                ctx.y,
                ctx.fit_idx,
                ctx.val_idx,
                "class_weight",
                seed=ctx.seed,
            )
            p_v2_cw = predict_torch(net_cw, batch_sup)
            all_rows.append(
                dict(
                    task=task,
                    method="mes_v2_sup_cw",
                    seed=ctx.seed,
                    fold=ctx.fold,
                    **eval_metrics(ctx, p_v2_cw),
                )
            )

            # (d) MES-v2 terkalibrasi (Sup-MES + GatedResidualGNN + bce standar,
            # kalibrasi dijaga)
            net_bce = GatedResidualGNN(
                batch_sup["x"].shape[1],
                batch_sup["mask"].shape[1],
                ctx.out_dim,
                "gcn",
                config.HIDDEN_DIM,
                config.DROPOUT,
            )
            net_bce = train_torch(
                net_bce,
                batch_sup,
                ctx.y,
                ctx.fit_idx,
                ctx.val_idx,
                "none",
                seed=ctx.seed,
            )
            p_v2_bce = predict_torch(net_bce, batch_sup)
            all_rows.append(
                dict(
                    task=task,
                    method="mes_v2_sup_bce",
                    seed=ctx.seed,
                    fold=ctx.fold,
                    **eval_metrics(ctx, p_v2_bce),
                )
            )

            # (e) Sup-MES Graph murni (gnn saja pada Sup-MES tanpa xgboost, untuk
            # menilai kualitas graph langsung)
            batch_sup_nb = to_batch(ctx.ff, g_sup, base_logit=np.zeros_like(base_logit))
            net_pure = GatedResidualGNN(
                batch_sup_nb["x"].shape[1],
                batch_sup_nb["mask"].shape[1],
                ctx.out_dim,
                "gcn",
                config.HIDDEN_DIM,
                config.DROPOUT,
            )
            net_pure = train_torch(
                net_pure,
                batch_sup_nb,
                ctx.y,
                ctx.fit_idx,
                ctx.val_idx,
                "class_weight",
                seed=ctx.seed,
            )
            p_pure = predict_torch(net_pure, batch_sup_nb)
            all_rows.append(
                dict(
                    task=task,
                    method="sup_mes_gnn_only",
                    seed=ctx.seed,
                    fold=ctx.fold,
                    **eval_metrics(ctx, p_pure),
                )
            )

        print(f"Finished {task} in {time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(all_rows)
    df_hom = pd.DataFrame(hom_rows)
    df.to_csv(OUT / "mes_v2_results.csv", index=False)
    df_hom.to_csv(OUT / "mes_v2_homophily.csv", index=False)

    print("\n=== EDGE HOMOPHILY (Mean over 15 splits) ===")
    print(
        df_hom.groupby(["task", "graph"])[["homophily_all", "homophily_test"]]
        .mean()
        .round(4)
    )

    print("\n=== PERFORMANCE SUMMARY (Mean over 15 splits) ===")
    cols = ["auroc", "auprc", "bacc_tuned", "f1_tuned", "recall_05", "recall_tuned"]
    print(df.groupby(["task", "method"])[cols].mean().round(4))

    print("\n=== PAIRED WILCOXON vs xgb_cw (AUROC) ===")
    for task in TASKS:
        sub = df[df["task"] == task]
        base = (
            sub[sub["method"] == "xgb_cw"].sort_values(["seed", "fold"])["auroc"].values
        )
        for m in ["mes_orig", "mes_v2_sup_cw", "mes_v2_sup_bce", "sup_mes_gnn_only"]:
            cur = sub[sub["method"] == m].sort_values(["seed", "fold"])["auroc"].values
            diff = cur - base
            try:
                p = wilcoxon(cur, base).pvalue
            except Exception:
                p = 1.0
            print(
                f"{task:15s} | {m:16s} | dAUROC={diff.mean():+.4f} | "
                f"wins={(diff>0).sum():2d}/15 | p={p:.4f}"
            )


if __name__ == "__main__":
    main()
