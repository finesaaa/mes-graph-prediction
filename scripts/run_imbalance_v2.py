# experiment 2: metode class-imbalance lanjutan pada MES-Graph
# membandingkan:
#  1. MES-Graph class-weighted standar (pos_weight = n-/n+)
# 2. logit adjustment (menon et al., iclr 2021): bce terkalibrasi + post-hoc tau *
# log(pi_neg/pi_pos)
# 3. class-balanced focal loss (cui et al., cvpr 2019): effective number weighting +
# focal gamma=1.5
#  4. availability-stratified class weighting: bobot per (label, completeness_bin)
#     menargetkan fn rate tinggi pada patient lengkap yang ditemukan di error analysis
#
# jalankan:
#   export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#   .venv/bin/python scripts/run_imbalance_v2.py

import copy
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

from mesgraph import config

config.USE_ODIR_KEYWORDS = False  # harus di-set sebelum mesgraph.data diimport
from mesgraph.baselines import _base_xgb_logit, val_threshold
from mesgraph.data import load_task
from mesgraph.experiment import iterate_folds
from mesgraph.models import ResidualGNN
from mesgraph.training import as_2d, predict_torch, set_seed, to_batch

OUT = ROOT / "results/v2"
OUT.mkdir(exist_ok=True)
TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]


def train_custom_loss(
    model,
    batch,
    y,
    fit_idx,
    val_idx,
    sample_weights=None,
    focal_gamma=0.0,
    pos_w=None,
    seed=0,
):
    set_seed(seed)
    Y = torch.tensor(as_2d(y), dtype=torch.float32)
    fit_t = torch.tensor(fit_idx)
    val_t = torch.tensor(val_idx)
    sw = (
        None
        if sample_weights is None
        else torch.tensor(sample_weights[fit_idx], dtype=torch.float32).unsqueeze(-1)
    )
    sw_val = (
        None
        if sample_weights is None
        else torch.tensor(sample_weights[val_idx], dtype=torch.float32).unsqueeze(-1)
    )
    pw = None if pos_w is None else torch.tensor([pos_w], dtype=torch.float32)

    opt = torch.optim.Adam(
        model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY
    )
    best_loss, best_state, wait = np.inf, copy.deepcopy(model.state_dict()), 0

    def compute_loss(logits, target, w_vec):
        bce = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=pw, reduction="none"
        )
        if focal_gamma > 0:
            p_t = torch.exp(
                -F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            )
            bce = ((1.0 - p_t) ** focal_gamma) * bce
        if w_vec is not None:
            bce = bce * w_vec
        return bce.mean()

    for _ in range(config.EPOCHS):
        model.train()
        opt.zero_grad()
        loss = compute_loss(model(batch)[fit_t], Y[fit_t], sw)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            vloss = compute_loss(model(batch)[val_t], Y[val_t], sw_val).item()
        if vloss < best_loss - 1e-4:
            best_loss, best_state, wait = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= config.PATIENCE:
                break

    model.load_state_dict(best_state)
    return model


def make_mes_net(in_dim, out_dim):
    net = ResidualGNN(in_dim, out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT)
    nn.init.zeros_(net.head.weight)
    nn.init.zeros_(net.head.bias)
    return net


def eval_with_completeness(ctx, prob, logit_adj_tau=None):
    y_te = np.asarray(ctx.y[ctx.test_idx], dtype=int)
    p_all = np.asarray(prob, dtype=float).copy()

    if logit_adj_tau is not None:
        # post-hoc logit adjustment: logit + tau * log(n_neg / n_pos)
        y_fit = np.asarray(ctx.y[ctx.fit_idx], dtype=int)
        log_prior_ratio = np.log((len(y_fit) - y_fit.sum()) / max(y_fit.sum(), 1))
        eps = 1e-6
        raw_l = np.log(
            np.clip(p_all, eps, 1 - eps) / (1 - np.clip(p_all, eps, 1 - eps))
        )
        # tuning tau di validation set untuk balanced accuracy
        y_val = np.asarray(ctx.y[ctx.val_idx], dtype=int)
        best_tau, best_ba = 0.0, -1.0
        for tau in np.linspace(0.0, 1.5, 31):
            p_val = 1.0 / (1.0 + np.exp(-(raw_l[ctx.val_idx] + tau * log_prior_ratio)))
            ba = balanced_accuracy_score(y_val, (p_val >= 0.5).astype(int))
            if ba > best_ba:
                best_ba, best_tau = ba, tau
        p_all = 1.0 / (1.0 + np.exp(-(raw_l + best_tau * log_prior_ratio)))

    p_te = p_all[ctx.test_idx]
    thr = val_threshold(ctx, p_all)
    pred_05 = (p_te >= 0.5).astype(int)
    pred_t = (p_te >= thr).astype(int)

    # fn rate khusus patient lengkap (semua modality observed)
    is_complete_te = ctx.ff.A[ctx.test_idx].sum(axis=1) == ctx.ff.A.shape[1]
    pos_comp = is_complete_te & (y_te == 1)
    fn_complete_05 = (
        float((pred_05[pos_comp] == 0).mean()) if pos_comp.sum() > 0 else np.nan
    )

    return {
        "auroc": float(roc_auc_score(y_te, p_te)),
        "auprc": float(average_precision_score(y_te, p_te)),
        "bacc_05": float(balanced_accuracy_score(y_te, pred_05)),
        "f1_05": float(f1_score(y_te, pred_05, average="macro", zero_division=0)),
        "recall_05": float(recall_score(y_te, pred_05, zero_division=0)),
        "bacc_tuned": float(balanced_accuracy_score(y_te, pred_t)),
        "f1_tuned": float(f1_score(y_te, pred_t, average="macro", zero_division=0)),
        "recall_tuned": float(recall_score(y_te, pred_t, zero_division=0)),
        "fn_complete_05": fn_complete_05,
    }


def main():
    config.USE_ODIR_KEYWORDS = False
    rows = []

    for task in TASKS:
        t0 = time.time()
        data = load_task(task)
        print(f"\n=== Running Imbalance-v2 on {task} ===", flush=True)

        for ctx in iterate_folds(data, seeds=config.SEEDS):
            base_logit = _base_xgb_logit(ctx, base="xgb")
            batch = to_batch(ctx.ff, ctx.graph("hybrid"), base_logit=base_logit)
            in_dim = batch["x"].shape[1]
            y_fit = np.asarray(ctx.y[ctx.fit_idx], dtype=int)
            n_pos = max(int(y_fit.sum()), 1)
            n_neg = max(int(len(y_fit) - n_pos), 1)

            # 1. baseline: class weighting standar
            net1 = make_mes_net(in_dim, ctx.out_dim)
            net1 = train_custom_loss(
                net1,
                batch,
                ctx.y,
                ctx.fit_idx,
                ctx.val_idx,
                pos_w=n_neg / n_pos,
                seed=ctx.seed,
            )
            rows.append(
                dict(
                    task=task,
                    method="std_class_weight",
                    seed=ctx.seed,
                    fold=ctx.fold,
                    **eval_with_completeness(ctx, predict_torch(net1, batch)),
                )
            )

            # 2. logit adjustment (menon et al., iclr 2021)
            net2 = make_mes_net(in_dim, ctx.out_dim)
            net2 = train_custom_loss(
                net2, batch, ctx.y, ctx.fit_idx, ctx.val_idx, pos_w=None, seed=ctx.seed
            )
            rows.append(
                dict(
                    task=task,
                    method="logit_adjustment",
                    seed=ctx.seed,
                    fold=ctx.fold,
                    **eval_with_completeness(
                        ctx, predict_torch(net2, batch), logit_adj_tau=True
                    ),
                )
            )

            # 3. class-balanced focal loss (cui et al., cvpr 2019, beta=0.99, gamma=1.5)
            beta = 0.99
            eff_pos = (1.0 - beta) / (1.0 - beta**n_pos)
            eff_neg = (1.0 - beta) / (1.0 - beta**n_neg)
            cb_pw = eff_pos / eff_neg
            net3 = make_mes_net(in_dim, ctx.out_dim)
            net3 = train_custom_loss(
                net3,
                batch,
                ctx.y,
                ctx.fit_idx,
                ctx.val_idx,
                pos_w=cb_pw,
                focal_gamma=1.5,
                seed=ctx.seed,
            )
            rows.append(
                dict(
                    task=task,
                    method="cb_focal_loss",
                    seed=ctx.seed,
                    fold=ctx.fold,
                    **eval_with_completeness(ctx, predict_torch(net3, batch)),
                )
            )

            # 4. availability-stratified class weighting
            # stratum = (label, is_complete)
            is_comp = (ctx.ff.A.sum(axis=1) == ctx.ff.A.shape[1]).astype(int)
            sw = np.ones(len(ctx.y), dtype=np.float32)
            fit_comp = is_comp[ctx.fit_idx]
            for lbl in (0, 1):
                for cmp_flag in (0, 1):
                    cnt = int(((y_fit == lbl) & (fit_comp == cmp_flag)).sum())
                    if cnt > 0:
                        # inverse frekuensi stratum, dinormalisasi ke mean ~1
                        w_stratum = len(y_fit) / (4.0 * cnt)
                        sw[
                            (np.asarray(ctx.y, dtype=int) == lbl)
                            & (is_comp == cmp_flag)
                        ] = w_stratum
            sw = sw / np.mean(sw[ctx.fit_idx])
            net4 = make_mes_net(in_dim, ctx.out_dim)
            net4 = train_custom_loss(
                net4,
                batch,
                ctx.y,
                ctx.fit_idx,
                ctx.val_idx,
                sample_weights=sw,
                seed=ctx.seed,
            )
            rows.append(
                dict(
                    task=task,
                    method="avail_stratified_weight",
                    seed=ctx.seed,
                    fold=ctx.fold,
                    **eval_with_completeness(ctx, predict_torch(net4, batch)),
                )
            )

        print(f"Finished {task} in {time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "imbalance_v2_results.csv", index=False)
    cols = [
        "auroc",
        "auprc",
        "bacc_05",
        "f1_05",
        "recall_05",
        "bacc_tuned",
        "f1_tuned",
        "fn_complete_05",
    ]
    print("\n=== ADVANCED IMBALANCE SUMMARY (Mean over 15 splits) ===")
    print(df.groupby(["task", "method"])[cols].mean().round(4))


if __name__ == "__main__":
    main()
