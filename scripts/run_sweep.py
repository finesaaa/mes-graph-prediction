# baseline missing-modality dari literatur dan sweep missing rate buatan
#
# study "natural": tiga cohort apa adanya, MES-Graph dibandingkan dengan baseline
# literatur
# study "sweep"  : pasien lengkap pada ODIR-5K dan UPenn-GBM, modality dihapus acak
# (MCAR)
#                  dengan missing rate 0 sampai 60%, tanpa mengubah label atau split
#
# metric utama: AUROC dan AUPRC (tanpa threshold), recall dan F1 macro pada threshold
# yang di-tune di validation set; recall pada threshold 0,5 disimpan sebagai pembanding
#
# jalankan dari root repo (macOS: dua env var wajib):
#     export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#     .venv/bin/python scripts/run_sweep.py natural
#     .venv/bin/python scripts/run_sweep.py sweep
# hasil per (study, cohort, rate, seed) ke results/sweep/, resumable

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

config.USE_ODIR_KEYWORDS = False
OUT = ROOT / "results/sweep" / ("quick" if config.QUICK else "")
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from mesgraph.baselines import (  # noqa: E402
    graph_correction,
    m3care_style,
    moddrop,
    muse_style,
    val_threshold,
)
from mesgraph.data import load_task  # noqa: E402
from mesgraph.experiment import iterate_folds  # noqa: E402
from mesgraph.missing import complete_subset, inject_missing  # noqa: E402
from mesgraph.pipelines import early_fusion, neural_fusion  # noqa: E402

NATURAL_TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]
SWEEP_TASKS = {"odir-5k-binary": ["demographics"], "upenn-gbm": ["clinical"]}
RATES = [0.0] if config.QUICK else [0.0, 0.2, 0.4, 0.6]


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def natural_methods():
    return {
        "xgboost": early_fusion("xgb"),
        "transformer_masking": neural_fusion("transformer", missing="mask"),
        "moddrop": moddrop(),
        "m3care_style": m3care_style(),
        "muse_style": muse_style(),
        "mes_graph": graph_correction("hybrid"),
    }


def sweep_methods():
    return {
        "xgboost": early_fusion("xgb"),
        "transformer_masking": neural_fusion("transformer", missing="mask"),
        "moddrop": moddrop(),
        "m3care_style": m3care_style(),
        "muse_style": muse_style(),
        "mes_graph_naive": graph_correction("naive"),
        "mes_graph_mes": graph_correction("equal"),
        "mes_graph_hybrid": graph_correction("hybrid"),
    }


def threshold_metrics(y, prob, thr):
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    rec_pos = tp / max(tp + fn, 1)
    rec_neg = tn / max(tn + fp, 1)
    prec_pos = tp / max(tp + fp, 1)
    prec_neg = tn / max(tn + fn, 1)
    f1_pos = 2 * prec_pos * rec_pos / max(prec_pos + rec_pos, 1e-12)
    f1_neg = 2 * prec_neg * rec_neg / max(prec_neg + rec_neg, 1e-12)
    return rec_pos, (f1_pos + f1_neg) / 2


def evaluate_fold(ctx, prob):
    prob = np.asarray(prob)[: ctx.data.n]
    y, idx = ctx.y, ctx.test_idx
    thr = val_threshold(ctx, prob)
    rec_tuned, f1_tuned = threshold_metrics(y[idx], prob[idx], thr)
    rec_05, f1_05 = threshold_metrics(y[idx], prob[idx], 0.5)
    return {
        "auroc": roc_auc_score(y[idx], prob[idx]),
        "auprc": average_precision_score(y[idx], prob[idx]),
        "threshold": thr,
        "recall_tuned": rec_tuned,
        "f1_macro_tuned": f1_tuned,
        "recall_05": rec_05,
        "f1_macro_05": f1_05,
    }


def run(study, task, rate, data, methods):
    for seed in config.SEEDS:
        path = OUT / f"{study}_{task}_r{int(rate * 100):02d}_s{seed}.csv"
        if path.exists() and not config.RERUN:
            stamp(f"lewati {path.name}")
            continue
        rows = []
        for ctx in iterate_folds(data, seeds=[seed]):
            for name, method in methods.items():
                t0 = time.time()
                prob = method(ctx)["prob"]
                rows.append(
                    {
                        "study": study,
                        "task": task,
                        "rate": rate,
                        "method": name,
                        "seed": ctx.seed,
                        "fold": ctx.fold,
                        "n_test": len(ctx.test_idx),
                        "seconds": time.time() - t0,
                        **evaluate_fold(ctx, prob),
                    }
                )
            stamp(f"{study} {task} rate={rate} seed={seed} fold={ctx.fold} selesai")
        pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    study = sys.argv[1] if len(sys.argv) > 1 else "natural"
    if study == "natural":
        for task in NATURAL_TASKS:
            run("natural", task, 0.0, load_task(task), natural_methods())
    elif study == "sweep":
        for task, protected in SWEEP_TASKS.items():
            base = complete_subset(load_task(task))
            stamp(f"{task}: {base.n} pasien lengkap, modality {base.modality_names}")
            for rate in RATES:
                data = inject_missing(base, rate, protected)
                run("sweep", task, rate, data, sweep_methods())
    print("done")
