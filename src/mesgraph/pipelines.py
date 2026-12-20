# method yang dipakai ulang di beberapa stage
#
# setiap fungsi di sini mengembalikan `method(ctx)` untuk experiment.run_methods
# parameter `prepare` adalah hook opsional untuk class-imbalance handling:
#   prepare(ctx, ff, y, fit_idx) -> (ff, y, fit_idx, sample_idx)
# hook dipanggil setelah missing-modality handling dan sebelum graph construction,
# dan hanya boleh memodifikasi training (fit) data

import torch

from . import config
from .graph import build_graph, graph_impute
from .metrics import tune_threshold
from .models import CrossAttentionFusion, MLP, MultimodalTransformer, ProposedGraphModel
from .training import fit_predict_sklearn, predict_torch, to_batch, train_torch


def _identity_prepare(ctx, ff, y, fit_idx):
    return ff, y, fit_idx, None


# threshold default 0.5, atau tuning pada validation set (i6)
def _finish(ctx, prob, tune):
    out = {"prob": prob}
    if tune:
        out["threshold"] = tune_threshold(
            ctx.task, ctx.y[ctx.val_idx], prob[ctx.val_idx]
        )
    return out


# early fusion: concatenation embedding semua modality -> lr / xgboost / mlp
# ff_fn: opsional, mengganti FoldFeatures (misalnya hasil imputation di notebook 04)
# imbalance: "class_weight" | "none" | "focal" (focal hanya untuk mlp)
def early_fusion(
    model="xgb",
    imbalance="class_weight",
    with_mask=True,
    ff_fn=None,
    prepare=None,
    tune=False,
):
    prepare = prepare or _identity_prepare

    def method(ctx):
        ff = ff_fn(ctx) if ff_fn else ctx.ff
        ff, y, fit_idx, sample_idx = prepare(ctx, ff, ctx.y, ctx.fit_idx)
        train_rows = fit_idx if sample_idx is None else sample_idx
        X = ff.concat(with_mask=with_mask)

        if model in ("lr", "xgb", "lgbm", "cat"):
            prob = fit_predict_sklearn(
                model,
                X[train_rows],
                y[train_rows],
                X,
                class_weight=(imbalance == "class_weight"),
                seed=ctx.seed,
            )
        else:
            net = MLP(X.shape[1], ctx.out_dim, config.HIDDEN_DIM, config.DROPOUT)
            batch = {"x": torch.tensor(X)}
            net = train_torch(
                net,
                batch,
                y,
                fit_idx,
                ctx.val_idx,
                imbalance,
                sample_idx,
                seed=ctx.seed,
            )
            prob = predict_torch(net, batch)
        return _finish(ctx, prob, tune)

    return method


# joint fusion berbasis token modality: cross-attention (f6) atau transformer (f7)
def neural_fusion(
    arch="cross_attention", missing="mask", imbalance="class_weight", ff_fn=None
):
    def method(ctx):
        ff = ff_fn(ctx) if ff_fn else ctx.ff
        model_cls = (
            CrossAttentionFusion if arch == "cross_attention" else MultimodalTransformer
        )
        net = model_cls(
            ff.dims,
            ctx.out_dim,
            d=config.HIDDEN_DIM,
            dropout=config.DROPOUT,
            missing=missing,
        )
        batch = to_batch(ff)
        net = train_torch(
            net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, imbalance, seed=ctx.seed
        )
        return {"prob": predict_torch(net, batch)}

    return method


# proposed availability-aware, correlation-aware, imbalance-aware graph model
# langkah per fold:
# 1. graph construction dari embedding (pool = fit set, default scheme = hybrid)
# 2. graph-based imputation untuk modality yang missing (jika impute=True)
# 3. imbalance hook (prepare) untuk resampling training node, jika ada
# 4. graph dibangun ulang jika training node berubah (misalnya synthetic node smote)
# 5. training ProposedGraphModel dengan masking + gating modality hasil imputation
def proposed_graph(
    scheme="hybrid",
    lam=None,
    k=None,
    impute=True,
    conv="gcn",
    imbalance="class_weight",
    prepare=None,
    tune=False,
    ff_fn=None,
):
    lam = config.HYBRID_LAMBDA if lam is None else lam
    k = config.KNN_K if k is None else k
    prepare = prepare or _identity_prepare

    def method(ctx):
        ff = ff_fn(ctx) if ff_fn else ctx.ff
        if ff_fn is None:
            graph = ctx.graph(scheme, lam, k)
        else:
            graph = build_graph(ff, ctx.y, ctx.fit_idx, scheme, lam, k)

        if impute:
            ff = graph_impute(ff, graph, k)

        ff_new, y_new, fit_new, sample_idx = prepare(ctx, ff, ctx.y, ctx.fit_idx)
        if ff_new is not ff:
            # training node berubah (synthetic node), graph dibangun ulang dengan pool
            # baru
            graph = build_graph(ff_new, y_new, fit_new, scheme, lam, k)

        net = ProposedGraphModel(
            ff_new.dims,
            ctx.out_dim,
            conv,
            config.HIDDEN_DIM,
            config.DROPOUT,
            imputed=impute,
        )
        batch = to_batch(ff_new, graph)
        net = train_torch(
            net,
            batch,
            y_new,
            fit_new,
            ctx.val_idx,
            imbalance,
            sample_idx,
            seed=ctx.seed,
        )
        prob = predict_torch(net, batch)[: ctx.data.n]
        return _finish(ctx, prob, tune)

    return method
