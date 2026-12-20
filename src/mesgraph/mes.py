# MES-Graph: expert base availability-aware, supervised graph, dan gated residual gnn
#
# - expert base: satu expert per modality (out-of-fold) + stacker logistic regression
# - supervised graph: cosine similarity pada modality bersama, dibobot auroc modality
# - gated residual gnn: koreksi residual pada base logit

import numpy as np
import torch
import torch.nn as nn
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .baselines import _base_xgb_logit, val_threshold
from .graph import EPS, PatientGraph, _cosine, knn_graph
from .models import GraphEncoder
from .splits import stratify_key
from .training import fit_predict_sklearn

# jumlah fold untuk out-of-fold bagian dalam
N_INNER = 5


# supervised MES graph tanpa leakage:
# 1) auroc oof 5-fold bagian dalam per modality pada pool_idx -> w_m = max(0, auroc -
# 0.5)^2 + eps
# 2) opsional proyeksi tiap modality dengan plsregression yang di-fit hanya pada baris
# observed di pool_idx
# 3) cosine similarity availability-aware hanya pada modality bersama M_ij
def build_supervised_mes_graph(ff, y, pool_idx, k=10, use_pls=True, n_comp=4):
    n, M = ff.A.shape
    y_arr = np.asarray(y, dtype=int)
    w_mod = np.zeros(M, dtype=np.float64)
    proj_Z = {}

    for idx_m, m in enumerate(ff.names):
        rows = pool_idx[ff.A[pool_idx, idx_m] == 1]
        Xm_pool = ff.Z[m][rows].astype(np.float64)
        ym_pool = y_arr[rows]
        if len(rows) < 10 or len(np.unique(ym_pool)) < 2:
            w_mod[idx_m] = 1e-4
            proj_Z[m] = ff.Z[m].astype(np.float32)
            continue

        # auroc oof 5-fold bagian dalam, hanya pada fit pool
        n_splits = min(5, int(np.bincount(ym_pool).min()))
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            oof = np.zeros(len(rows), dtype=np.float64)
            for tr, te in skf.split(Xm_pool, ym_pool):
                clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")
                clf.fit(Xm_pool[tr], ym_pool[tr])
                oof[te] = clf.predict_proba(Xm_pool[te])[:, 1]
            auc_m = float(roc_auc_score(ym_pool, oof))
        else:
            auc_m = 0.5
        w_mod[idx_m] = max(0.0, auc_m - 0.5) ** 2 + 1e-4

        if use_pls:
            nc = max(1, min(n_comp, Xm_pool.shape[1], len(rows) - 1))
            pls = PLSRegression(n_components=nc, scale=True)
            pls.fit(Xm_pool, ym_pool.astype(np.float64))
            Zp = pls.transform(ff.Z[m].astype(np.float64))
            # nolkan baris yang missing
            Zp[ff.A[:, idx_m] == 0] = 0.0
            # standardisasi dengan statistik observed dari pool
            mu = Zp[rows].mean(axis=0, keepdims=True)
            sd = Zp[rows].std(axis=0, keepdims=True) + EPS
            Zp = (Zp - mu) / sd
            Zp[ff.A[:, idx_m] == 0] = 0.0
            proj_Z[m] = Zp.astype(np.float32)
        else:
            proj_Z[m] = ff.Z[m].astype(np.float32)

    num = np.zeros((n, n), dtype=np.float32)
    denom = np.zeros((n, n), dtype=np.float32)
    count = np.zeros((n, n), dtype=np.float32)
    for idx_m, m in enumerate(ff.names):
        a = ff.A[:, idx_m].astype(np.float32)
        shared = np.outer(a, a)
        s = _cosine(proj_Z[m]) * shared
        num += float(w_mod[idx_m]) * s
        denom += float(w_mod[idx_m]) * shared
        count += shared

    E = num / np.maximum(denom, EPS)
    E[count == 0] = -np.inf
    edge_index, edge_weight = knn_graph(E, pool_idx, k)
    return PatientGraph(edge_index, edge_weight, E, np.asarray(pool_idx)), w_mod


# ego-neighbor gated residual gnn (MES-Graph v2): trust per node antara fitur ego dan
# neighborhood graph, diskalakan faktor residual gamma yang dipelajari supaya logit
# xgboost yang kuat tetap terjaga
class GatedResidualGNN(nn.Module):

    def __init__(self, in_dim, mask_dim, out_dim, conv="gcn", hidden=32, dropout=0.5):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout)
        )
        self.gnn = GraphEncoder(hidden, hidden, conv=conv, layers=2, dropout=dropout)
        self.gate = nn.Linear(2 * hidden + mask_dim, hidden)
        self.head = nn.Linear(hidden, out_dim)
        self.gamma = nn.Parameter(torch.tensor(0.2))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, batch):
        h0 = self.inp(batch["x"])
        g = self.gnn(h0, batch["edge_index"], batch["edge_weight"])
        alpha = torch.sigmoid(
            self.gate(torch.cat([h0, g, batch["mask"].float()], dim=1))
        )
        u = alpha * g + (1.0 - alpha) * h0
        return batch["base_logit"] + self.gamma * self.head(u)


def eval_metrics(ctx, prob):
    y_te = np.asarray(ctx.y[ctx.test_idx], dtype=int)
    p_te = np.asarray(prob, dtype=float)[ctx.test_idx]
    thr = val_threshold(ctx, prob)
    pred_05 = (p_te >= 0.5).astype(int)
    pred_t = (p_te >= thr).astype(int)
    return {
        "auroc": float(roc_auc_score(y_te, p_te)),
        "auprc": float(average_precision_score(y_te, p_te)),
        "recall_05": float(recall_score(y_te, pred_05, zero_division=0)),
        "f1_05": float(f1_score(y_te, pred_05, average="macro", zero_division=0)),
        "bacc_05": float(balanced_accuracy_score(y_te, pred_05)),
        "recall_tuned": float(recall_score(y_te, pred_t, zero_division=0)),
        "f1_tuned": float(f1_score(y_te, pred_t, average="macro", zero_division=0)),
        "bacc_tuned": float(balanced_accuracy_score(y_te, pred_t)),
    }


def to_logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# input stacker: logit expert yang di-mask, availability mask, dan logit early-fusion
def stack_features(experts, A, base_logit):
    return np.column_stack([experts * A, A, base_logit])


# satu entry point untuk semua learner, class-weighted, probabilitas kelas positif
def fit_predict(learner, Xtr, ytr, Xpred, seed):
    if learner in ("lr", "xgb"):
        return fit_predict_sklearn(learner, Xtr, ytr, Xpred, seed=seed)
    if len(np.unique(ytr)) < 2:
        return np.full(len(Xpred), float(ytr[0]))
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        n_jobs=4,
        random_state=seed,
    )
    return rf.fit(Xtr, ytr).predict_proba(Xpred)[:, 1]


def expert_logits(ctx, learner):
    ff, y, fit, n = ctx.ff, ctx.y, ctx.fit_idx, ctx.ff.A.shape[0]
    cols = []
    for j, m in enumerate(ff.names):
        Z, obs = ff.Z[m], ff.A[:, j] == 1
        out = np.zeros(n)
        rows = fit[obs[fit]]
        if len(rows) >= 10 and len(np.unique(y[rows])) == 2:
            out[:] = to_logit(fit_predict(learner, Z[rows], y[rows], Z, ctx.seed))
            k = min(N_INNER, int(np.bincount(y[rows]).min()))
            if k >= 2:
                for tr, te in StratifiedKFold(
                    k, shuffle=True, random_state=ctx.seed
                ).split(rows, y[rows]):
                    out[rows[te]] = to_logit(
                        fit_predict(
                            learner, Z[rows[tr]], y[rows[tr]], Z[rows[te]], ctx.seed
                        )
                    )
        out[~obs] = 0.0
        cols.append(out)
    return np.column_stack(cols)


# logit out-of-fold di fit set, logit model yang di-fit pada seluruh fit set untuk
# sisanya
def early_logit(ctx, learner):
    X, fit = ctx.ff.concat(with_mask=True), ctx.fit_idx
    prob = np.asarray(
        fit_predict(learner, X[fit], ctx.y[fit], X, ctx.seed), dtype=float
    )
    skf = StratifiedKFold(N_INNER, shuffle=True, random_state=ctx.seed)
    for tr, te in skf.split(fit, stratify_key(ctx.y[fit], min_count=N_INNER)):
        prob[fit[te]] = fit_predict(
            learner, X[fit[tr]], ctx.y[fit[tr]], X[fit[te]], ctx.seed
        )
    return to_logit(prob), prob


def stacked_logit(ctx, learner, early, C=0.5):
    fit, y, A = ctx.fit_idx, ctx.y, ctx.ff.A.astype(float)
    S = stack_features(expert_logits(ctx, learner), A, early)
    mk = lambda: LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    out = mk().fit(S[fit], y[fit]).decision_function(S)
    for tr, te in StratifiedKFold(N_INNER, shuffle=True, random_state=ctx.seed).split(
        fit, stratify_key(y[fit], min_count=N_INNER)
    ):
        out[fit[te]] = mk().fit(S[fit[tr]], y[fit[tr]]).decision_function(S[fit[te]])
    return out


# availability-pattern expert base: logit out-of-fold untuk fit patient, logit model fit
# untuk sisanya
def pattern_expert_logit(ctx, C=0.5):
    key = "pe_logit"
    if key in ctx.cache:
        return ctx.cache[key]
    fit, y, A = ctx.fit_idx, ctx.y, ctx.ff.A.astype(float)
    S = stack_features(expert_logits(ctx, "xgb"), A, _base_xgb_logit(ctx, base="xgb"))

    def fit_lr(rows):
        return LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(
            S[rows], y[rows]
        )

    out = fit_lr(fit).decision_function(S)
    skf = StratifiedKFold(N_INNER, shuffle=True, random_state=ctx.seed)
    for tr, te in skf.split(fit, stratify_key(y[fit], min_count=N_INNER)):
        out[fit[te]] = fit_lr(fit[tr]).decision_function(S[fit[te]])
    ctx.cache[key] = out
    return out
