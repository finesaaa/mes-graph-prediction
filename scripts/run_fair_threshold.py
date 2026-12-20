# perbandingan adil graph correction vs base: threshold keduanya di-tune di validation
# set
#
# perbandingan utama (ditetapkan sebelum run): graph_correction vs base class weight,
# metrik utama AUROC, AUPRC, recall_tuned, f1_macro_tuned; cohort mmist dengan fitur
# penuh dan clingen
#
#     export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#     .venv/bin/python scripts/run_fair_threshold.py

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402
from run_sweep import evaluate_fold, stamp  # noqa: E402

from mesgraph import config  # noqa: E402
from mesgraph.baselines import graph_correction  # noqa: E402
from mesgraph.data import load_task  # noqa: E402
from mesgraph.experiment import iterate_folds  # noqa: E402
from mesgraph.pipelines import early_fusion  # noqa: E402

OUT = ROOT / "results/fair"
OUT.mkdir(exist_ok=True)
TASKS = ["mmist-ccrcc-clingen", "mmist-ccrcc"]
BASES = ["xgb"]  # lgbm dan cat belum terpasang di .venv lokal


def methods():
    out = {}
    for base in BASES:
        out[f"{base}_class_weight"] = early_fusion(model=base, imbalance="class_weight")
        out[f"{base}_graph"] = graph_correction("hybrid", base=base)
    return out


if __name__ == "__main__":
    for task in TASKS:
        data = load_task(task)
        for seed in config.SEEDS:
            path = OUT / f"fair_{task}_s{seed}.csv"
            if path.exists() and not config.RERUN:
                continue
            rows = []
            for ctx in iterate_folds(data, seeds=[seed]):
                for name, method in methods().items():
                    prob = method(ctx)["prob"]
                    rows.append(
                        dict(
                            task=task,
                            method=name,
                            seed=ctx.seed,
                            fold=ctx.fold,
                            **evaluate_fold(ctx, prob),
                        )
                    )
                stamp(f"{task} seed={seed} fold={ctx.fold} selesai")
            pd.DataFrame(rows).to_csv(path, index=False)
    print("done")
