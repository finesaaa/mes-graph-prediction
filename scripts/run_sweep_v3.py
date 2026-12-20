# sweep missingness injection dengan MES-Graph penuh (expert base + supervised graph +
# gated gcn)
#
# subset lengkap sama, injection mcar sama (seed 12345), protected modality sama, dan
# fold sama dengan scripts/run_sweep.py, sehingga baris berpasangan dengan baseline lama
# per split
# xgboost dijalankan ulang untuk memastikan split dan data hasil injection identik
#
# jalankan dari root repo:
#   export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#   .venv/bin/python scripts/run_sweep_v3.py
# output: results/sweep_v3/sweep_v3_<task>_r<rate>_s<seed>.csv, bisa dilanjutkan

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

config.USE_ODIR_KEYWORDS = False  # harus di-set sebelum mesgraph.data diimport

import pandas as pd  # noqa: E402
from run_sweep import RATES, SWEEP_TASKS, evaluate_fold, stamp  # noqa: E402

from mesgraph.data import load_task  # noqa: E402
from mesgraph.experiment import iterate_folds  # noqa: E402
from mesgraph.mes import (
    GatedResidualGNN,
    build_supervised_mes_graph,
    pattern_expert_logit,
)
from mesgraph.missing import complete_subset, inject_missing  # noqa: E402
from mesgraph.pipelines import early_fusion  # noqa: E402
from mesgraph.training import predict_torch, to_batch, train_torch  # noqa: E402

OUT = ROOT / "results/sweep_v3"
OUT.mkdir(exist_ok=True)


# probabilitas MES-Graph penuh untuk satu fold
def mes_graph_full(ctx):
    base = pattern_expert_logit(ctx)
    graph, _ = build_supervised_mes_graph(
        ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=True, n_comp=4
    )
    batch = to_batch(ctx.ff, graph, base_logit=base)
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
    return predict_torch(net, batch)


# satu pasangan (task, rate) pada semua seed
def run(task, rate, data):
    xgb = early_fusion("xgb")
    methods = {
        "xgboost": lambda ctx: xgb(ctx)["prob"],
        "mes_graph_full": mes_graph_full,
    }
    for seed in config.SEEDS:
        path = OUT / f"sweep_v3_{task}_r{int(rate * 100):02d}_s{seed}.csv"
        if path.exists() and not config.RERUN:
            stamp(f"skip {path.name}")
            continue
        rows = []
        for ctx in iterate_folds(data, seeds=[seed]):
            for name, method in methods.items():
                t0 = time.time()
                prob = method(ctx)
                rows.append(
                    dict(
                        study="sweep",
                        task=task,
                        rate=rate,
                        method=name,
                        seed=ctx.seed,
                        fold=ctx.fold,
                        n_test=len(ctx.test_idx),
                        seconds=time.time() - t0,
                        **evaluate_fold(ctx, prob),
                    )
                )
            stamp(f"{task} rate={rate} seed={seed} fold={ctx.fold} done")
        pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    for task, protected in SWEEP_TASKS.items():
        base = complete_subset(load_task(task))
        stamp(f"{task}: {base.n} complete patients, modalities {base.modality_names}")
        for rate in RATES:
            run(task, rate, inject_missing(base, rate, protected))
    print("done")
