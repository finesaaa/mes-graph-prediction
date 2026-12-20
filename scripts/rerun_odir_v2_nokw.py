# jalankan ulang hanya odir-5k-binary dengan USE_ODIR_KEYWORDS=False yang di-set sebelum
# mesgraph.data diimport,
# lalu ganti baris odir-5k-binary di results/v2/*.csv

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from mesgraph import config

config.USE_ODIR_KEYWORDS = False  # harus di-set sebelum mesgraph.data diimport

import numpy as np
import pandas as pd
from run_efficiency_bench import count_params
from run_imbalance_v2 import eval_with_completeness, make_mes_net, train_custom_loss

from mesgraph.baselines import M3CareStyle, MuseStyle, _base_xgb_logit, graph_correction
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.graph import build_graph, edge_homophily
from mesgraph.mes import GatedResidualGNN, build_supervised_mes_graph, eval_metrics
from mesgraph.models import MultimodalTransformer, ResidualGNN
from mesgraph.pipelines import early_fusion
from mesgraph.training import fit_predict_sklearn, predict_torch, to_batch, train_torch

OUT = ROOT / "results/v2"
TASK = "odir-5k-binary"


def main():
    data = load_task(TASK)
    print(
        f"Loaded {TASK}: n={data.n}, modalities={list(data.modalities.keys())}",
        flush=True,
    )
    assert (
        "keywords" not in data.modalities and "text" not in data.modalities
    ), f"Leakage! {data.modalities.keys()}"

    # 1. efficiency bench ODIR-5K tanpa keywords (fold 0)
    t0 = time.time()
    ctx0 = next(iterate_folds(data, seeds=[0]))
    X0 = ctx0.ff.concat(with_mask=True)
    eff_rows = []

    t = time.perf_counter()
    g0 = build_graph(
        ctx0.ff,
        ctx0.y,
        ctx0.fit_idx,
        scheme="hybrid",
        lam=config.HYBRID_LAMBDA,
        k=config.KNN_K,
    )
    graph_ms = (time.perf_counter() - t) * 1000.0

    t = time.perf_counter()
    _ = fit_predict_sklearn(
        "xgb",
        X0[ctx0.fit_idx],
        ctx0.y[ctx0.fit_idx],
        X0[ctx0.test_idx],
        class_weight=True,
        seed=0,
    )
    eff_rows.append(
        dict(
            task=TASK,
            n=data.n,
            model="XGBoost",
            params=0,
            graph_ms=0.0,
            train_s=time.perf_counter() - t,
            infer_ms_per_pt=np.nan,
        )
    )

    batch_ng = to_batch(ctx0.ff)
    for mname, net in [
        (
            "Multimodal Transformer",
            MultimodalTransformer(
                ctx0.ff.dims, ctx0.out_dim, d=config.HIDDEN_DIM, dropout=config.DROPOUT
            ),
        ),
        (
            "M3Care-style",
            M3CareStyle(
                ctx0.ff.dims,
                ctx0.out_dim,
                ctx0.fit_idx,
                data.n,
                config.HIDDEN_DIM,
                config.DROPOUT,
            ),
        ),
        (
            "MUSE-style",
            MuseStyle(
                ctx0.ff.dims,
                ctx0.out_dim,
                ctx0.fit_idx,
                data.n,
                config.HIDDEN_DIM,
                config.DROPOUT,
            ),
        ),
    ]:
        t = time.perf_counter()
        net = train_torch(
            net, batch_ng, ctx0.y, ctx0.fit_idx, ctx0.val_idx, "class_weight", seed=0
        )
        tr_s = time.perf_counter() - t
        t = time.perf_counter()
        _ = predict_torch(net, batch_ng)
        inf_ms = (time.perf_counter() - t) * 1000.0 / data.n
        eff_rows.append(
            dict(
                task=TASK,
                n=data.n,
                model=mname,
                params=count_params(net),
                graph_ms=0.0,
                train_s=tr_s,
                infer_ms_per_pt=inf_ms,
            )
        )

    t = time.perf_counter()
    bl0 = _base_xgb_logit(ctx0, base="xgb")
    batch_g0 = to_batch(ctx0.ff, g0, base_logit=bl0)
    net_mes = ResidualGNN(
        batch_g0["x"].shape[1], ctx0.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT
    )
    net_mes = train_torch(
        net_mes, batch_g0, ctx0.y, ctx0.fit_idx, ctx0.val_idx, "class_weight", seed=0
    )
    mes_s = time.perf_counter() - t
    t = time.perf_counter()
    _ = predict_torch(net_mes, batch_g0)
    inf_ms = (time.perf_counter() - t) * 1000.0 / data.n
    eff_rows.append(
        dict(
            task=TASK,
            n=data.n,
            model="MES-Graph",
            params=count_params(net_mes),
            graph_ms=graph_ms,
            train_s=mes_s,
            infer_ms_per_pt=inf_ms,
        )
    )

    df_eff = pd.read_csv(OUT / "efficiency_bench.csv")
    df_eff = pd.concat(
        [df_eff[df_eff["task"] != TASK], pd.DataFrame(eff_rows)], ignore_index=True
    )
    df_eff.to_csv(OUT / "efficiency_bench.csv", index=False)
    print(f"Updated efficiency_bench.csv in {time.time() - t0:.1f}s", flush=True)

    # 2. MES-v2 + Imbalance-v2 pada ODIR-5K tanpa keywords (15 split)
    t0 = time.time()
    mes_rows, hom_rows, imb_rows = [], [], []
    xgb_cw = early_fusion(model="xgb", imbalance="class_weight")
    orig_mes = graph_correction("hybrid", base="xgb")

    for ctx in iterate_folds(data, seeds=config.SEEDS):
        g_naive = build_graph(
            ctx.ff, ctx.y, ctx.fit_idx, scheme="naive", k=config.KNN_K
        )
        g_hyb = ctx.graph("hybrid")
        g_auroc, _ = build_supervised_mes_graph(
            ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=False
        )
        g_sup, _ = build_supervised_mes_graph(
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
                    task=TASK,
                    seed=ctx.seed,
                    fold=ctx.fold,
                    graph=gname,
                    homophily_all=edge_homophily(gobj.edge_index, ctx.y),
                    homophily_test=edge_homophily(
                        gobj.edge_index, ctx.y, target_nodes=ctx.test_idx
                    ),
                )
            )

        base_logit = _base_xgb_logit(ctx, base="xgb")
        mes_rows.append(
            dict(
                task=TASK,
                method="xgb_cw",
                seed=ctx.seed,
                fold=ctx.fold,
                **eval_metrics(ctx, xgb_cw(ctx)["prob"]),
            )
        )
        mes_rows.append(
            dict(
                task=TASK,
                method="mes_orig",
                seed=ctx.seed,
                fold=ctx.fold,
                **eval_metrics(ctx, orig_mes(ctx)["prob"]),
            )
        )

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
        mes_rows.append(
            dict(
                task=TASK,
                method="mes_v2_sup_cw",
                seed=ctx.seed,
                fold=ctx.fold,
                **eval_metrics(ctx, predict_torch(net_cw, batch_sup)),
            )
        )

        net_bce = GatedResidualGNN(
            batch_sup["x"].shape[1],
            batch_sup["mask"].shape[1],
            ctx.out_dim,
            "gcn",
            config.HIDDEN_DIM,
            config.DROPOUT,
        )
        net_bce = train_torch(
            net_bce, batch_sup, ctx.y, ctx.fit_idx, ctx.val_idx, "none", seed=ctx.seed
        )
        mes_rows.append(
            dict(
                task=TASK,
                method="mes_v2_sup_bce",
                seed=ctx.seed,
                fold=ctx.fold,
                **eval_metrics(ctx, predict_torch(net_bce, batch_sup)),
            )
        )

        # imbalance-v2
        batch_h = to_batch(ctx.ff, g_hyb, base_logit=base_logit)
        in_dim = batch_h["x"].shape[1]
        y_fit = np.asarray(ctx.y[ctx.fit_idx], dtype=int)
        n_pos = max(int(y_fit.sum()), 1)
        n_neg = max(int(len(y_fit) - n_pos), 1)

        net1 = train_custom_loss(
            make_mes_net(in_dim, ctx.out_dim),
            batch_h,
            ctx.y,
            ctx.fit_idx,
            ctx.val_idx,
            pos_w=n_neg / n_pos,
            seed=ctx.seed,
        )
        imb_rows.append(
            dict(
                task=TASK,
                method="std_class_weight",
                seed=ctx.seed,
                fold=ctx.fold,
                **eval_with_completeness(ctx, predict_torch(net1, batch_h)),
            )
        )

        net2 = train_custom_loss(
            make_mes_net(in_dim, ctx.out_dim),
            batch_h,
            ctx.y,
            ctx.fit_idx,
            ctx.val_idx,
            pos_w=None,
            seed=ctx.seed,
        )
        imb_rows.append(
            dict(
                task=TASK,
                method="logit_adjustment",
                seed=ctx.seed,
                fold=ctx.fold,
                **eval_with_completeness(
                    ctx, predict_torch(net2, batch_h), logit_adj_tau=True
                ),
            )
        )

        beta = 0.99
        cb_pw = ((1.0 - beta) / (1.0 - beta**n_pos)) / (
            (1.0 - beta) / (1.0 - beta**n_neg)
        )
        net3 = train_custom_loss(
            make_mes_net(in_dim, ctx.out_dim),
            batch_h,
            ctx.y,
            ctx.fit_idx,
            ctx.val_idx,
            pos_w=cb_pw,
            focal_gamma=1.5,
            seed=ctx.seed,
        )
        imb_rows.append(
            dict(
                task=TASK,
                method="cb_focal_loss",
                seed=ctx.seed,
                fold=ctx.fold,
                **eval_with_completeness(ctx, predict_torch(net3, batch_h)),
            )
        )

        is_comp = (ctx.ff.A.sum(axis=1) == ctx.ff.A.shape[1]).astype(int)
        sw = np.ones(len(ctx.y), dtype=np.float32)
        fit_comp = is_comp[ctx.fit_idx]
        for lbl in (0, 1):
            for cmp_flag in (0, 1):
                cnt = int(((y_fit == lbl) & (fit_comp == cmp_flag)).sum())
                if cnt > 0:
                    sw[
                        (np.asarray(ctx.y, dtype=int) == lbl) & (is_comp == cmp_flag)
                    ] = len(y_fit) / (4.0 * cnt)
        sw = sw / np.mean(sw[ctx.fit_idx])
        net4 = train_custom_loss(
            make_mes_net(in_dim, ctx.out_dim),
            batch_h,
            ctx.y,
            ctx.fit_idx,
            ctx.val_idx,
            sample_weights=sw,
            seed=ctx.seed,
        )
        imb_rows.append(
            dict(
                task=TASK,
                method="avail_stratified_weight",
                seed=ctx.seed,
                fold=ctx.fold,
                **eval_with_completeness(ctx, predict_torch(net4, batch_h)),
            )
        )

    for fname, new_rows in [
        ("mes_v2_results.csv", mes_rows),
        ("mes_v2_homophily.csv", hom_rows),
        ("imbalance_v2_results.csv", imb_rows),
    ]:
        df_old = pd.read_csv(OUT / fname)
        df_new = pd.concat(
            [df_old[df_old["task"] != TASK], pd.DataFrame(new_rows)], ignore_index=True
        )
        df_new.to_csv(OUT / fname, index=False)

    print(f"Finished ODIR-5K no-keywords in {time.time() - t0:.1f}s", flush=True)
    print("\n=== ODIR-5K NO-KEYWORDS HOMOPHILY ===")
    print(
        pd.DataFrame(hom_rows)
        .groupby("graph")[["homophily_all", "homophily_test"]]
        .mean()
        .round(4)
    )
    print("\n=== ODIR-5K NO-KEYWORDS MES-V2 ===")
    print(
        pd.DataFrame(mes_rows)
        .groupby("method")[
            ["auroc", "auprc", "bacc_tuned", "f1_tuned", "recall_05", "recall_tuned"]
        ]
        .mean()
        .round(4)
    )
    print("\n=== ODIR-5K NO-KEYWORDS IMBALANCE-V2 ===")
    print(
        pd.DataFrame(imb_rows)
        .groupby("method")[
            [
                "auroc",
                "auprc",
                "bacc_05",
                "f1_05",
                "recall_05",
                "bacc_tuned",
                "f1_tuned",
                "fn_complete_05",
            ]
        ]
        .mean()
        .round(4)
    )


if __name__ == "__main__":
    main()
