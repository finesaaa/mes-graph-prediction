# evaluation metrics: f1 macro, recall, precision, accuracy, balanced accuracy

import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)

MAIN_METRICS = [
    "f1_macro",
    "recall_macro",
    "precision_macro",
    "accuracy",
    "balanced_accuracy",
]
EXTRA_METRICS = ["recall_pos", "precision_pos", "c_index", "hamming_loss"]


def binary_metrics(y, prob, threshold=0.5, time=None, event=None):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        # kelas positif = minority / non-survivor (os12) atau normal (odir binary)
        "recall_pos": recall_score(y, pred, pos_label=1, zero_division=0),
        "precision_pos": precision_score(y, pred, pos_label=1, zero_division=0),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    if time is not None:
        # c-index sebagai secondary survival metric, risk score = probabilitas death
        out["c_index"] = harrell_c_index(time, event, prob)
    return out


def multilabel_metrics(Y, P, threshold=0.5):
    threshold = np.broadcast_to(np.asarray(threshold, dtype=float), (Y.shape[1],))
    pred = (P >= threshold).astype(int)
    bal_acc = [balanced_accuracy_score(Y[:, j], pred[:, j]) for j in range(Y.shape[1])]
    return {
        "f1_macro": f1_score(Y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(Y, pred, average="macro", zero_division=0),
        "precision_macro": precision_score(Y, pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(Y, pred),  # subset accuracy untuk multilabel
        "balanced_accuracy": float(np.mean(bal_acc)),  # rata-rata per label
        "hamming_loss": hamming_loss(Y, pred),
    }


def evaluate(task, y, prob, threshold=0.5, time=None, event=None):
    if task == "binary":
        return binary_metrics(y, prob, threshold, time, event)
    return multilabel_metrics(y, prob, threshold)


# harrell c-index: proporsi pasangan comparable yang urutan risk-nya benar
def harrell_c_index(time, event, risk):
    time, event, risk = map(np.asarray, (time, event, risk))
    is_valid = ~np.isnan(time) & ~np.isnan(event)
    time, event, risk = time[is_valid], event[is_valid], risk[is_valid]

    # pasangan (i, j) comparable jika i mengalami event dan time_i < time_j
    comparable = (event[:, None] == 1) & (time[:, None] < time[None, :])
    concordant = (risk[:, None] > risk[None, :]) & comparable
    ties = (risk[:, None] == risk[None, :]) & comparable
    n_pairs = comparable.sum()
    if n_pairs == 0:
        return np.nan
    return float((concordant.sum() + 0.5 * ties.sum()) / n_pairs)


# cari threshold yang memaksimalkan f1 macro pada validation set
# multilabel -> satu threshold per label (f1 binary label tersebut)
def tune_threshold(task, y_val, p_val, grid=np.linspace(0.05, 0.95, 91)):
    if task == "binary":
        scores = [
            f1_score(y_val, (p_val >= t).astype(int), average="macro", zero_division=0)
            for t in grid
        ]
        return float(grid[int(np.argmax(scores))])

    best = []
    for j in range(y_val.shape[1]):
        scores = [
            f1_score(y_val[:, j], (p_val[:, j] >= t).astype(int), zero_division=0)
            for t in grid
        ]
        best.append(grid[int(np.argmax(scores))])
    return np.array(best)


# mean ± std lintas seed dan fold, metric yang seluruhnya kosong tidak ditampilkan
def summarize(df, group_cols=("task", "method"), metrics=None):
    metrics = metrics or [
        m
        for m in MAIN_METRICS + EXTRA_METRICS
        if m in df.columns and df[m].notna().any()
    ]
    agg = df.groupby(list(group_cols), sort=False)[metrics].agg(["mean", "std"])

    table = pd.DataFrame(index=agg.index)
    for m in metrics:
        table[m] = (
            agg[(m, "mean")].map("{:.3f}".format)
            + " ± "
            + agg[(m, "std")].map("{:.3f}".format)
        )
    return table


# tampilkan tabel terpisah untuk task binary (os12 + odir binary) dan multilabel
def show_summary(df, **kwargs):
    is_multilabel = df["task"].str.endswith("multilabel")
    for title, part in [
        ("binary tasks", df[~is_multilabel]),
        ("multilabel task", df[is_multilabel]),
    ]:
        if len(part):
            print(title)
            display(summarize(part, **kwargs))
