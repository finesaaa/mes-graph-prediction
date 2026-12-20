# unified patient-level protocol: loop seed x fold yang sama untuk semua experiment
#
# setiap method adalah fungsi `method(ctx) -> dict` dengan key:
# - "prob"      : probabilitas untuk semua patient (n,) atau (n, L)
# - "threshold" : opsional, default 0.5
# - "eval_idx"  : opsional, subset test patient yang dievaluasi (misalnya f0 atau m0)

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .data import load_task
from .graph import build_graph
from .metrics import evaluate
from .preprocess import build_fold_features
from .splits import patient_folds, split_fit_val


@dataclass
class FoldContext:
    data: object
    seed: int
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    fit_idx: np.ndarray
    val_idx: np.ndarray
    ff: object
    cache: dict = field(default_factory=dict)

    @property
    def y(self):
        return self.data.y

    @property
    def task(self):
        return self.data.task

    @property
    def out_dim(self):
        return 1 if self.data.task == "binary" else self.data.y.shape[1]

    # graph default fold ini (pool = fit set), di-cache supaya tidak dihitung ulang
    def graph(self, scheme="hybrid", lam=None, k=None):
        lam = config.HYBRID_LAMBDA if lam is None else lam
        k = config.KNN_K if k is None else k
        key = ("graph", scheme, lam, k)
        if key not in self.cache:
            self.cache[key] = build_graph(
                self.ff, self.y, self.fit_idx, scheme=scheme, lam=lam, k=k
            )
        return self.cache[key]


# generator FoldContext untuk setiap seed dan fold
# urutan anti-leakage: split per patient -> fit/val split di dalam training fold
# -> preprocessing di-fit hanya pada fit set
def iterate_folds(data, seeds=None, n_folds=None):
    seeds = config.SEEDS if seeds is None else seeds
    n_folds = config.N_FOLDS if n_folds is None else n_folds

    for seed in seeds:
        for fold, (train_idx, test_idx) in enumerate(
            patient_folds(data, seed, n_folds)
        ):
            fit_idx, val_idx = split_fit_val(train_idx, data.y, seed, config.VAL_SIZE)
            ff = build_fold_features(data, fit_idx, seed)
            yield FoldContext(
                data, seed, fold, train_idx, test_idx, fit_idx, val_idx, ff
            )


# jalankan semua method pada fold yang sama, lalu hitung metric pada test fold
# test fold selalu dievaluasi dengan distribusi kelas asli (tanpa resampling)
def run_methods(
    data, methods, seeds=None, n_folds=None, keep_predictions=False, verbose=True
):
    rows, preds = [], []
    n_avail = data.availability_matrix().sum(1)

    for ctx in iterate_folds(data, seeds, n_folds):
        for name, method in methods.items():
            t0 = time.time()
            out = method(ctx)

            # buang synthetic node (smote) jika ada
            prob = np.asarray(out["prob"])[: data.n]
            idx = np.asarray(out.get("eval_idx", ctx.test_idx))
            thr = out.get("threshold", 0.5)
            time_arr = None if data.time is None else data.time[idx]
            event_arr = None if data.event is None else data.event[idx]

            metrics = evaluate(
                data.task, data.y[idx], prob[idx], thr, time_arr, event_arr
            )
            rows.append(
                {
                    "task": data.name,
                    "method": name,
                    "seed": ctx.seed,
                    "fold": ctx.fold,
                    "n_test": len(idx),
                    "seconds": time.time() - t0,
                    **metrics,
                }
            )
            if keep_predictions:
                preds.append(
                    _prediction_frame(data, name, ctx, idx, prob, thr, n_avail)
                )

        if verbose:
            print(f"[{data.name}] seed={ctx.seed} fold={ctx.fold} selesai")

    results = pd.DataFrame(rows)
    if keep_predictions:
        return results, pd.concat(preds, ignore_index=True)
    return results


# prediction per test patient, multilabel -> satu kolom y_, prob_, pred_ per label
def _prediction_frame(data, method, ctx, idx, prob, thr, n_avail):
    frame = pd.DataFrame(
        {
            "task": data.name,
            "method": method,
            "seed": ctx.seed,
            "fold": ctx.fold,
            "patient_id": data.patient_ids[idx],
            "n_available": n_avail[idx],
        }
    )

    if data.task == "binary":
        frame["y"], frame["prob"], frame["threshold"] = data.y[idx], prob[idx], thr
        frame["pred"] = (prob[idx] >= thr).astype(int)
        return frame

    thr = np.broadcast_to(np.asarray(thr, dtype=float), (len(data.label_names),))
    for j, label in enumerate(data.label_names):
        frame[f"y_{label}"] = data.y[idx, j]
        frame[f"prob_{label}"] = prob[idx, j]
        frame[f"pred_{label}"] = (prob[idx, j] >= thr[j]).astype(int)
    return frame


def save_results(df, filename, index=False):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / filename
    df.to_csv(path, index=index)
    return path


# simpan tabel hasil satu proses (misalnya tabel eda) ke results/, lalu kembalikan df
def save_table(df, filename):
    path = save_results(df, filename, index=True)
    print(f"tabel disimpan: {path.relative_to(config.ROOT)}")
    return df


# simpan figure ke results/figures/
def save_figure(fig, filename):
    folder = config.RESULTS_DIR / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / filename, dpi=150, bbox_inches="tight")
    print(f"figure disimpan: {(folder / filename).relative_to(config.ROOT)}")


# evaluation metric agregat (mean dan std lintas seed x fold) dalam bentuk numerik
def metric_summary(results):
    skip = {"task", "method", "seed", "fold", "seconds"}
    cols = [
        c
        for c in results.columns
        if c not in skip
        and pd.api.types.is_numeric_dtype(results[c])
        and results[c].notna().any()
    ]
    agg = results.groupby(["task", "method"], sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{stat}" for c, stat in agg.columns]
    return agg.reset_index()


# jalankan satu experiment untuk semua task lalu simpan empat file:
# - {name}_results.csv          : evaluation metric per (task, method, seed, fold)
# - {name}_predictions.csv      : prediction per test patient (y, prob, threshold, pred)
# - {name}_summary.csv          : evaluation metric mean dan std per (task, method)
# - {name}_confusion_matrix.csv : tn, fp, fn, tp per (task, method[, label])
# jika file sudah ada (dan RERUN=False), hasil cukup di-load
def run_experiment(name, methods_fn, tasks=None):
    path = config.RESULTS_DIR / f"{name}_results.csv"
    if path.exists() and not config.RERUN:
        print(f"load hasil tersimpan: {path.relative_to(config.ROOT)}")
        return pd.read_csv(path)

    results, predictions = [], []
    for task in tasks or config.TASKS:
        data = load_task(task)
        r, p = run_methods(data, methods_fn(data), keep_predictions=True)
        results.append(r)
        predictions.append(p)

    results = pd.concat(results, ignore_index=True)
    predictions = pd.concat(predictions, ignore_index=True)
    save_results(results, f"{name}_results.csv")
    save_results(predictions, f"{name}_predictions.csv")
    save_results(metric_summary(results), f"{name}_summary.csv")
    save_results(confusion_table(predictions), f"{name}_confusion_matrix.csv")
    print(
        f"hasil disimpan: results/{name}_results.csv, _predictions.csv, "
        "_summary.csv, _confusion_matrix.csv"
    )
    return results


# confusion matrix (tn, fp, fn, tp) per (task, method), diagregasi lintas seed dan fold
# binary -> satu baris (label = positive class), multilabel -> satu baris per label
# setiap patient dites sekali per seed, jadi total = n_patient x n_seed
def confusion_table(predictions):
    rows = []
    for (task, method), part in predictions.groupby(["task", "method"], sort=False):
        if "y" in part and part["y"].notna().any():
            labels = [("positive", "y", "pred")]
        else:
            labels = [
                (c[2:], c, f"pred_{c[2:]}")
                for c in part.columns
                if c.startswith("y_") and part[c].notna().any()
            ]

        for label, y_col, pred_col in labels:
            y, p = part[y_col].astype(int), part[pred_col].astype(int)
            rows.append(
                {
                    "task": task,
                    "method": method,
                    "label": label,
                    "tn": int(((y == 0) & (p == 0)).sum()),
                    "fp": int(((y == 0) & (p == 1)).sum()),
                    "fn": int(((y == 1) & (p == 0)).sum()),
                    "tp": int(((y == 1) & (p == 1)).sum()),
                }
            )
    return pd.DataFrame(rows)


def load_predictions(name):
    return pd.read_csv(config.RESULTS_DIR / f"{name}_predictions.csv")


# confusion matrix tersimpan dari satu experiment, opsional difilter per task
def load_confusion(name, task=None):
    cm = pd.read_csv(config.RESULTS_DIR / f"{name}_confusion_matrix.csv")
    return cm if task is None else cm[cm["task"] == task]


# jalankan experiment `fn()` lalu simpan csv, jika csv sudah ada (dan RERUN=False) cukup
# load
def run_or_load(filename, fn):
    path = config.RESULTS_DIR / filename
    if path.exists() and not config.RERUN:
        print(f"load hasil tersimpan: {path}")
        return pd.read_csv(path)

    df = fn()
    save_results(df, filename)
    print(f"hasil disimpan: {path.relative_to(config.ROOT)}")
    return df
