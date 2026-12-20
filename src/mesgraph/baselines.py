# baseline missing-modality dari literatur, ditulis ulang di atas embedding yang sama
#
# - moddrop      : modality dropout saat training (neverova et al., 2016)
# - m3care       : imputation di ruang laten dari neighbor yang mirip, end-to-end (zhang
# et al., 2022)
# - muse         : message passing pada graph bipartit patient-modality (wu et al.,
# 2024)
#
# semuanya versi yang disederhanakan, bukan kode resmi penulis asli:
# input embedding fold yang sama, hidden size dan optimizer yang sama dengan model lain,
# neighbor / aggregation hanya dari fit pool (inductive, tanpa label)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

from . import config
from .metrics import tune_threshold
from .models import MultimodalTransformer, ResidualGNN
from .splits import stratify_key
from .training import (
    fit_predict_sklearn,
    logit,
    predict_torch,
    to_batch,
    train_torch,
)


# ------------------------------------------------------------------ moddrop
class ModDropTransformer(MultimodalTransformer):
    def __init__(self, *args, p_drop=0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.p_drop = p_drop

    def forward(self, batch):
        if self.training and self.p_drop > 0:
            mask = batch["mask"]
            dropped = mask & (torch.rand(mask.shape) > self.p_drop)
            # patient yang kehilangan semua modality memakai mask aslinya
            empty = ~dropped.any(dim=1)
            dropped[empty] = mask[empty]
            batch = {**batch, "mask": dropped}
        return super().forward(batch)


def moddrop(p_drop=0.3):
    def method(ctx):
        ff = ctx.ff
        net = ModDropTransformer(
            ff.dims,
            ctx.out_dim,
            d=config.HIDDEN_DIM,
            dropout=config.DROPOUT,
            missing="mask",
            p_drop=p_drop,
        )
        batch = to_batch(ff)
        net = train_torch(
            net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed
        )
        return {"prob": predict_torch(net, batch)}

    return method


# ------------------------------------------------------------------ m3care
class M3CareStyle(nn.Module):
    def __init__(
        self, dims, out_dim, pool_idx, n, hidden=32, dropout=0.5, k=10, tau=0.1
    ):
        super().__init__()
        self.enc = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout))
                for d in dims
            ]
        )
        pool = torch.zeros(n, dtype=torch.bool)
        pool[torch.as_tensor(pool_idx)] = True
        self.register_buffer("pool", pool)
        self.k, self.tau = k, tau
        self.head = nn.Sequential(
            nn.Linear(len(dims) * hidden + len(dims), hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, batch):
        mask = batch["mask"].float()
        h = torch.stack([e(t) for e, t in zip(self.enc, batch["tokens"])], dim=1)

        # ringkasan patient dari modality yang observed, similarity cosine di ruang
        # laten
        s = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        sn = F.normalize(s, dim=1)
        sim = sn @ sn.T
        sim = sim.masked_fill(torch.eye(len(sim), dtype=torch.bool), float("-inf"))

        out = []
        for m in range(h.shape[1]):
            donors = self.pool & (mask[:, m] > 0)
            n_donor = int(donors.sum())
            if n_donor == 0:
                out.append(h[:, m])
                continue
            k = min(self.k, n_donor)
            top, idx = sim.masked_fill(~donors.unsqueeze(0), float("-inf")).topk(
                k, dim=1
            )
            w = torch.softmax(top / self.tau, dim=1)
            imputed = (w.unsqueeze(-1) * h[:, m][idx]).sum(1)
            out.append(torch.where(mask[:, m : m + 1] > 0, h[:, m], imputed))
        return self.head(torch.cat([torch.stack(out, 1).flatten(1), mask], dim=1))


def m3care_style():
    def method(ctx):
        ff = ctx.ff
        net = M3CareStyle(
            ff.dims,
            ctx.out_dim,
            ctx.fit_idx,
            ctx.data.n,
            config.HIDDEN_DIM,
            config.DROPOUT,
        )
        batch = to_batch(ff)
        net = train_torch(
            net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed
        )
        return {"prob": predict_torch(net, batch)}

    return method


# ------------------------------------------------------------------ muse
class MuseStyle(nn.Module):
    def __init__(self, dims, out_dim, pool_idx, n, hidden=32, dropout=0.5, layers=2):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d, hidden) for d in dims])
        self.mod_emb = nn.Parameter(torch.randn(len(dims), hidden) * 0.1)
        self.lm = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.lp = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(layers)])
        pool = torch.zeros(n, dtype=torch.bool)
        pool[torch.as_tensor(pool_idx)] = True
        self.register_buffer("pool", pool)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden + len(dims), out_dim)

    def forward(self, batch):
        mask = batch["mask"].float()
        z = torch.stack([p(t) for p, t in zip(self.proj, batch["tokens"])], dim=1)
        count = mask.sum(1, keepdim=True).clamp(min=1)
        hp = (z * mask.unsqueeze(-1)).sum(1) / count
        hm = self.mod_emb
        pool_w = mask * self.pool.float().unsqueeze(1)
        for lm, lp in zip(self.lm, self.lp):
            # modality node membaca patient fit pool yang memiliki modality itu
            agg = (pool_w.T @ hp) / pool_w.sum(0).unsqueeze(1).clamp(min=1)
            hm = torch.relu(lm(hm + agg))
            # patient node membaca modality node yang observed, edge feature = embedding
            # patient
            msg = (mask.unsqueeze(-1) * (hm.unsqueeze(0) + z)).sum(1) / count
            hp = self.drop(torch.relu(lp(torch.cat([hp, msg], dim=1))))
        return self.head(torch.cat([hp, mask], dim=1))


def muse_style():
    def method(ctx):
        ff = ctx.ff
        net = MuseStyle(
            ff.dims,
            ctx.out_dim,
            ctx.fit_idx,
            ctx.data.n,
            config.HIDDEN_DIM,
            config.DROPOUT,
        )
        batch = to_batch(ff)
        net = train_torch(
            net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed
        )
        return {"prob": predict_torch(net, batch)}

    return method


# ------------------------------------------------------------------ mes-graph (koreksi
# graph)
def _base_xgb_logit(ctx, n_inner=5, base="xgb"):
    key = "base_logit" if base == "xgb" else f"base_logit_{base}"
    if key in ctx.cache:
        return ctx.cache[key]
    X, fit = ctx.ff.concat(with_mask=True), ctx.fit_idx
    prob = np.asarray(
        fit_predict_sklearn(base, X[fit], ctx.y[fit], X, seed=ctx.seed), dtype=float
    )
    skf = StratifiedKFold(n_inner, shuffle=True, random_state=ctx.seed)
    for tr, te in skf.split(fit, stratify_key(ctx.y[fit], min_count=n_inner)):
        prob[fit[te]] = fit_predict_sklearn(
            base, X[fit[tr]], ctx.y[fit[tr]], X[fit[te]], seed=ctx.seed
        )
    ctx.cache[key] = logit(prob)
    return ctx.cache[key]


def graph_correction(scheme="hybrid", base="xgb"):
    def method(ctx):
        batch = to_batch(
            ctx.ff, ctx.graph(scheme), base_logit=_base_xgb_logit(ctx, base=base)
        )
        net = ResidualGNN(
            batch["x"].shape[1], ctx.out_dim, "gcn", config.HIDDEN_DIM, config.DROPOUT
        )
        torch.nn.init.zeros_(net.head.weight)
        torch.nn.init.zeros_(net.head.bias)
        net = train_torch(
            net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed
        )
        return {"prob": predict_torch(net, batch)}

    return method


# probabilitas semua patient -> threshold dari validation set (dipakai untuk metric
# tuned)
def val_threshold(ctx, prob):
    return float(
        tune_threshold("binary", ctx.y[ctx.val_idx], np.asarray(prob)[ctx.val_idx])
    )
