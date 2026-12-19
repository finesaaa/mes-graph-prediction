# missingness injection sweep with the full MES-Graph (expert base + supervised graph + gated GCN)
#
# same complete subsets, same MCAR injection (seed 12345), same protected modality and same
# folds as scripts/run_sweep.py, so the rows pair with the earlier baselines split by split
# xgboost is rerun as a check that the splits and injected data are identical
#
# usage (from the repo root):
#   export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#   .venv/bin/python scripts/run_sweep_v3.py
# output: results/sweep_v3/sweep_v3_<task>_r<rate>_s<seed>.csv, resumable

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

config.USE_ODIR_KEYWORDS = False  # must be set before importing mesgraph.data

import pandas as pd  # noqa: E402

from run_mes_v2 import GatedResidualGNN, build_supervised_mes_graph  # noqa: E402
from run_mes_v3 import pattern_expert_logit  # noqa: E402
from run_sweep import RATES, SWEEP_TASKS, evaluate_fold, stamp  # noqa: E402
from mesgraph.data import load_task  # noqa: E402
from mesgraph.experiment import iterate_folds  # noqa: E402
from mesgraph.missing import complete_subset, inject_missing  # noqa: E402
from mesgraph.pipelines import early_fusion  # noqa: E402
from mesgraph.training import predict_torch, to_batch, train_torch  # noqa: E402

OUT = ROOT / "results/sweep_v3"
OUT.mkdir(exist_ok=True)


# full MES-Graph probability for one fold
def mes_graph_full(ctx):
    base = pattern_expert_logit(ctx)
    graph, _ = build_supervised_mes_graph(ctx.ff, ctx.y, ctx.fit_idx, k=config.KNN_K, use_pls=True, n_comp=4)
    batch = to_batch(ctx.ff, graph, base_logit=base)
    net = GatedResidualGNN(batch["x"].shape[1], batch["mask"].shape[1], ctx.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT)
    net = train_torch(net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed)
    return predict_torch(net, batch)


# one (task, rate) pair over all seeds
def run(task, rate, data):
    xgb = early_fusion("xgb")
    methods = {"xgboost": lambda ctx: xgb(ctx)["prob"], "mes_graph_full": mes_graph_full}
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
                rows.append(dict(study="sweep", task=task, rate=rate, method=name, seed=ctx.seed, fold=ctx.fold,
                                 n_test=len(ctx.test_idx), seconds=time.time() - t0, **evaluate_fold(ctx, prob)))
            stamp(f"{task} rate={rate} seed={seed} fold={ctx.fold} done")
        pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    for task, protected in SWEEP_TASKS.items():
        base = complete_subset(load_task(task))
        stamp(f"{task}: {base.n} complete patients, modalities {base.modality_names}")
        for rate in RATES:
            run(task, rate, inject_missing(base, rate, protected))
    print("done")
