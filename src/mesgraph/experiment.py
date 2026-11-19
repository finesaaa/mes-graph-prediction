"""unified patient-level protocol: loop seed x fold yang sama untuk semua experiment.

setiap method adalah fungsi `method(ctx) -> dict` dengan key:
- "prob"      : probabilitas untuk semua patient (n,) atau (n, L)
- "threshold" : opsional, default 0.5
- "eval_idx"  : opsional, subset test patient yang dievaluasi (misalnya f0 atau m0)
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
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

    def graph(self, scheme="hybrid", lam=None, k=None):
        """graph default fold ini (pool = fit set), di-cache agar tidak dihitung ulang."""
        lam = config.HYBRID_LAMBDA if lam is None else lam
        k = config.KNN_K if k is None else k
        key = ("graph", scheme, lam, k)
        if key not in self.cache:
            self.cache[key] = build_graph(self.ff, self.y, self.fit_idx, scheme=scheme, lam=lam, k=k)
        return self.cache[key]


def iterate_folds(data, seeds=None, n_folds=None):
    """generator FoldContext untuk setiap seed dan fold.

    urutan anti-leakage: split per patient -> fit/val split di dalam training fold ->
    preprocessing di-fit hanya pada fit set.
    """
    seeds = config.SEEDS if seeds is None else seeds
    n_folds = config.N_FOLDS if n_folds is None else n_folds
    for seed in seeds:
        for fold, (train_idx, test_idx) in enumerate(patient_folds(data, seed, n_folds)):
            fit_idx, val_idx = split_fit_val(train_idx, data.y, seed, config.VAL_SIZE)
            ff = build_fold_features(data, fit_idx, seed)
            yield FoldContext(data, seed, fold, train_idx, test_idx, fit_idx, val_idx, ff)


def run_methods(data, methods, seeds=None, n_folds=None, keep_predictions=False, verbose=True):
    """jalankan semua method pada fold yang sama, lalu hitung metric pada test fold.

    test fold selalu dievaluasi dengan distribusi kelas asli (tanpa resampling).
    """
    rows, preds = [], []
    n_avail = data.availability_matrix().sum(1)
    for ctx in iterate_folds(data, seeds, n_folds):
        for name, method in methods.items():
            t0 = time.time()
            out = method(ctx)
            prob = np.asarray(out["prob"])[: data.n]  # buang synthetic node (smote) jika ada
            idx = np.asarray(out.get("eval_idx", ctx.test_idx))
            thr = out.get("threshold", 0.5)
            time_arr = None if data.time is None else data.time[idx]
            event_arr = None if data.event is None else data.event[idx]
            m = evaluate(data.task, data.y[idx], prob[idx], thr, time_arr, event_arr)
            rows.append({"task": data.name, "method": name, "seed": ctx.seed, "fold": ctx.fold,
                         "n_test": len(idx), "seconds": time.time() - t0, **m})
            if keep_predictions:
                for i in idx:
                    preds.append({"task": data.name, "method": name, "seed": ctx.seed, "fold": ctx.fold,
                                  "patient_id": data.patient_ids[i], "y": data.y[i], "prob": prob[i],
                                  "threshold": thr, "n_available": n_avail[i]})
        if verbose:
            print(f"[{data.name}] seed={ctx.seed} fold={ctx.fold} selesai")
    results = pd.DataFrame(rows)
    return (results, pd.DataFrame(preds)) if keep_predictions else results


def save_results(df, filename):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / filename
    df.to_csv(path, index=False)
    return path


def run_or_load(filename, fn):
    """jalankan experiment `fn()` lalu simpan csv; jika csv sudah ada (dan RERUN=False), cukup load."""
    path = config.RESULTS_DIR / filename
    if path.exists() and not config.RERUN:
        print(f"load hasil tersimpan: {path}")
        return pd.read_csv(path)
    df = fn()
    save_results(df, filename)
    print(f"hasil disimpan ke: {path}")
    return df


def run_tasks(tasks, methods_fn, **kwargs):
    """jalankan run_methods untuk beberapa task; methods_fn(data) -> dict method."""
    from .data import load_task
    frames = []
    for task in tasks:
        data = load_task(task)
        frames.append(run_methods(data, methods_fn(data), **kwargs))
    return pd.concat(frames, ignore_index=True)
