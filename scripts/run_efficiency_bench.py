# experiment 4: benchmark efisiensi komputasi
# mengukur wall-clock cpu untuk graph build, training model, latency inference per
# patient,
# dan jumlah parameter trainable pada 3 cohort (MMIST-ccRCC, UPenn-GBM, ODIR-5K)
#
# jalankan:
#   export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#   .venv/bin/python scripts/run_efficiency_bench.py

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from mesgraph import config

config.USE_ODIR_KEYWORDS = False  # harus di-set sebelum mesgraph.data diimport
from mesgraph.baselines import M3CareStyle, MuseStyle, _base_xgb_logit
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.graph import build_graph
from mesgraph.models import MultimodalTransformer, ResidualGNN
from mesgraph.training import fit_predict_sklearn, predict_torch, to_batch, train_torch

OUT = ROOT / "results/v2"
OUT.mkdir(exist_ok=True)
TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    config.USE_ODIR_KEYWORDS = False
    rows = []

    for task in TASKS:
        data = load_task(task)
        # benchmark pada seed=0, fold=0 (timing cpu satu fold sebagai perwakilan)
        ctx = next(iterate_folds(data, seeds=[0]))
        X = ctx.ff.concat(with_mask=True)

        # 1. waktu graph construction (MES-Hybrid)
        t0 = time.perf_counter()
        g = build_graph(
            ctx.ff,
            ctx.y,
            ctx.fit_idx,
            scheme="hybrid",
            lam=config.HYBRID_LAMBDA,
            k=config.KNN_K,
        )
        graph_ms = (time.perf_counter() - t0) * 1000.0

        # 2. XGBoost
        t0 = time.perf_counter()
        _ = fit_predict_sklearn(
            "xgb",
            X[ctx.fit_idx],
            ctx.y[ctx.fit_idx],
            X[ctx.test_idx],
            class_weight=True,
            seed=0,
        )
        xgb_train_s = time.perf_counter() - t0
        rows.append(
            dict(
                task=task,
                n=data.n,
                model="XGBoost",
                params=0,
                graph_ms=0.0,
                train_s=xgb_train_s,
                infer_ms_per_pt=np.nan,
            )
        )

        # 3. Multimodal Transformer
        batch_ng = to_batch(ctx.ff)
        net_tr = MultimodalTransformer(
            ctx.ff.dims, ctx.out_dim, d=config.HIDDEN_DIM, dropout=config.DROPOUT
        )
        t0 = time.perf_counter()
        net_tr = train_torch(
            net_tr, batch_ng, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=0
        )
        tr_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = predict_torch(net_tr, batch_ng)
        inf_ms = (time.perf_counter() - t0) * 1000.0 / data.n
        rows.append(
            dict(
                task=task,
                n=data.n,
                model="Multimodal Transformer",
                params=count_params(net_tr),
                graph_ms=0.0,
                train_s=tr_s,
                infer_ms_per_pt=inf_ms,
            )
        )

        # 4. M3Care-style
        net_m3 = M3CareStyle(
            ctx.ff.dims,
            ctx.out_dim,
            ctx.fit_idx,
            data.n,
            config.HIDDEN_DIM,
            config.DROPOUT,
        )
        t0 = time.perf_counter()
        net_m3 = train_torch(
            net_m3, batch_ng, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=0
        )
        m3_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = predict_torch(net_m3, batch_ng)
        inf_ms = (time.perf_counter() - t0) * 1000.0 / data.n
        rows.append(
            dict(
                task=task,
                n=data.n,
                model="M3Care-style",
                params=count_params(net_m3),
                graph_ms=0.0,
                train_s=m3_s,
                infer_ms_per_pt=inf_ms,
            )
        )

        # 5. MUSE-style
        net_mu = MuseStyle(
            ctx.ff.dims,
            ctx.out_dim,
            ctx.fit_idx,
            data.n,
            config.HIDDEN_DIM,
            config.DROPOUT,
        )
        t0 = time.perf_counter()
        net_mu = train_torch(
            net_mu, batch_ng, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=0
        )
        mu_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = predict_torch(net_mu, batch_ng)
        inf_ms = (time.perf_counter() - t0) * 1000.0 / data.n
        rows.append(
            dict(
                task=task,
                n=data.n,
                model="MUSE-style",
                params=count_params(net_mu),
                graph_ms=0.0,
                train_s=mu_s,
                infer_ms_per_pt=inf_ms,
            )
        )

        # 6. MES-Graph (XGBoost OOF + Graph + GCN)
        t0 = time.perf_counter()
        base_logit = _base_xgb_logit(ctx, base="xgb")
        batch_g = to_batch(ctx.ff, g, base_logit=base_logit)
        net_mes = ResidualGNN(
            batch_g["x"].shape[1], ctx.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT
        )
        net_mes = train_torch(
            net_mes, batch_g, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=0
        )
        mes_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = predict_torch(net_mes, batch_g)
        inf_ms = (time.perf_counter() - t0) * 1000.0 / data.n
        rows.append(
            dict(
                task=task,
                n=data.n,
                model="MES-Graph",
                params=count_params(net_mes),
                graph_ms=graph_ms,
                train_s=mes_s,
                infer_ms_per_pt=inf_ms,
            )
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "efficiency_bench.csv", index=False)
    print("\n=== COMPUTATIONAL EFFICIENCY BENCHMARK (CPU, Single Fold) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
