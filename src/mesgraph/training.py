# training utilities: loss function, full-batch torch trainer, wrapper sklearn/xgboost

import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from . import config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def as_2d(y):
    y = np.asarray(y)
    return y[:, None] if y.ndim == 1 else y


# bobot kelas positif per label = n_negative / n_positive (weighted bce)
def pos_weight(y_fit):
    Y = as_2d(y_fit).astype(float)
    n_pos = Y.sum(0)
    return torch.tensor((len(Y) - n_pos) / np.maximum(n_pos, 1), dtype=torch.float32)


# focal loss (lin et al., 2017): menurunkan kontribusi sample yang sudah mudah
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p_t = torch.exp(-bce)
        return ((1 - p_t) ** self.gamma * bce).mean()


def make_loss(kind, y_fit):
    if kind == "class_weight":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight(y_fit))
    if kind == "focal":
        return FocalLoss()
    return nn.BCEWithLogitsLoss()


# ubah FoldFeatures (+ graph) menjadi dict tensor untuk model torch
def to_batch(ff, graph=None, base_logit=None):
    batch = {
        "x": torch.tensor(ff.concat(with_mask=True)),
        "tokens": [torch.tensor(ff.Z[m]) for m in ff.names],
        "mask": torch.tensor(ff.A, dtype=torch.bool),
    }
    if graph is not None:
        batch["edge_index"] = torch.tensor(graph.edge_index)
        batch["edge_weight"] = torch.tensor(graph.edge_weight)
    if base_logit is not None:
        batch["base_logit"] = torch.tensor(as_2d(base_logit), dtype=torch.float32)
    return batch


# full-batch training dengan early stopping berdasarkan validation loss
# sample_idx: index node yang masuk ke loss (boleh berulang untuk oversampling,
# atau subset untuk undersampling), default = fit_idx
def train_torch(
    model,
    batch,
    y,
    fit_idx,
    val_idx,
    loss_kind="class_weight",
    sample_idx=None,
    epochs=None,
    lr=None,
    patience=None,
    seed=0,
):
    set_seed(seed)
    epochs = epochs or config.EPOCHS
    lr = lr or config.LR
    patience = patience or config.PATIENCE

    Y = torch.tensor(as_2d(y), dtype=torch.float32)
    sample_idx = torch.tensor(fit_idx if sample_idx is None else sample_idx)
    val_idx = torch.tensor(val_idx)
    loss_fn = make_loss(loss_kind, as_2d(y)[np.asarray(sample_idx)])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)

    best_loss, best_state, wait = np.inf, copy.deepcopy(model.state_dict()), 0
    for _ in range(epochs):
        # training step pada node/sample training
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(batch)[sample_idx], Y[sample_idx])
        loss.backward()
        opt.step()

        # early stopping: simpan state dengan validation loss terendah
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(batch)[val_idx], Y[val_idx]).item()
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model


def predict_torch(model, batch):
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(batch)).numpy()
    return prob[:, 0] if prob.shape[1] == 1 else prob


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _make_sklearn(name, y_col, class_weight, seed):
    if name == "lr":
        return LogisticRegression(
            max_iter=2000, C=0.1, class_weight="balanced" if class_weight else None
        )
    if name == "xgb":
        scale_pos = (
            (len(y_col) - y_col.sum()) / max(y_col.sum(), 1) if class_weight else 1.0
        )
        return XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            random_state=seed,
            n_jobs=4,
            verbosity=0,
        )
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        scale_pos = (
            (len(y_col) - y_col.sum()) / max(y_col.sum(), 1) if class_weight else 1.0
        )
        return LGBMClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
    if name == "cat":
        from catboost import CatBoostClassifier

        scale_pos = (
            (len(y_col) - y_col.sum()) / max(y_col.sum(), 1) if class_weight else 1.0
        )
        return CatBoostClassifier(
            iterations=200,
            depth=3,
            learning_rate=0.05,
            scale_pos_weight=scale_pos,
            random_seed=seed,
            thread_count=4,
            verbose=0,
            allow_writing_files=False,
        )
    raise ValueError(name)


# fit model klasik lalu prediksi probabilitas
# multilabel pakai binary relevance (satu model per label), supaya class weighting
# (scale_pos_weight) bisa berbeda per label
def fit_predict_sklearn(name, X_train, y_train, X_pred, class_weight=True, seed=0):
    Y = as_2d(y_train)
    probs = []
    for j in range(Y.shape[1]):
        y_col = Y[:, j]
        if y_col.min() == y_col.max():
            # label konstan di training -> prediksi prior
            probs.append(np.full(len(X_pred), float(y_col[0])))
            continue
        model = _make_sklearn(name, y_col, class_weight, seed).fit(X_train, y_col)
        probs.append(model.predict_proba(X_pred)[:, 1])

    P = np.column_stack(probs)
    return P[:, 0] if P.shape[1] == 1 else P
