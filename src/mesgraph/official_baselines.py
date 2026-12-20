# M3Care dan MUSE dari repositori resmi penulisnya, diadaptasi ke embedding beku
# bersama dan protokol patient-level penelitian ini
#
#   external/M3Care  github.com/choczhang/M3Care  (tanpa file lisensi: dimuat saat
#                    runtime dari notebook, tidak pernah disalin ke repo ini)
#   external/MUSE    github.com/zzachw/MUSE       (MIT)
#
# yang resmi dan tidak diubah:
#   M3Care: guassian_kernel, GraphConvolution, MM_transformer_encoder (beserta
#           MultiHeadedAttention, SublayerConnection, PositionalEncoding), dan logika
#           forward: kernel similarity per modality dengan campuran simiProj/eps,
#           threshold yang dipelajari, dua layer gcn per modality, gate weight1/weight2,
#           token-type embedding, dua transformer encoder, proj1 + out_layer
#   MUSE:   FFNEncoder, MML (GNNStack, EdgeSAGEConv, edgedrop, loss contrastive
#           unsupervised dan supervised, classifier); isi forward sama dengan versi
#           resmi, dengan tiga modality yang di-hardcode digeneralisasi menjadi M
#
# yang diadaptasi (dilaporkan di paper):
#   - input encoder: encoder image/text/time-series resmi diganti
#     satu linear (M3Care) atau FFNEncoder (MUSE) per embedding modality beku
#   - M3Care menganggap setiap modality bisa missing (kode ODIR resmi hanya
#     menganggap teks diagnosis bisa missing, dan teks itu label leakage di sini)
#   - adjacency M3Care di-mask hanya di sisi donor (neighbor j harus mengamati m),
#     seperti di paper; notebook resmi memakai m_i * m_j, yang membuat
#     patient dengan modality missing tanpa neighbor
# - M3Care memakai seluruh node dengan donor hanya fit-set patient, jadi tidak ada test
# patient yang mengisi imputation patient lain, dan patient tidak pernah menjadi donor
# dirinya
#     (dengan self-loop hanya fit patient yang melihat fiturnya sendiri lewat gcn, dan
#     model tidak transfer ke validation dan test patient); auxiliary norm loss 1e-7
#     dibuang
#   - hyperparameter protokol bersama: hidden 32, dropout 0.5, Adam 1e-3, weight decay
#     1e-3, bce class-weighted, early stopping pada validation loss

import ast
import copy
import importlib.util
import json
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .training import as_2d, predict_torch, set_seed, to_batch, train_torch

EXT = config.ROOT / "external"


# ------------------------------------------------------------------ loading
_M3 = None
_M3_NAMES = {
    "clones",
    "LayerNorm",
    "attention",
    "MultiHeadedAttention",
    "PositionwiseFeedForward",
    "PositionalEncoding",
    "SublayerConnection",
    "MM_transformer_encoder",
    "euclidean_dist",
    "guassian_kernel",
    "GraphConvolution",
    "length_to_mask",
    "init_weights",
}


# jalankan (exec) class dan fungsi yang dibutuhkan dari notebook resmi
def m3care_namespace():
    global _M3
    if _M3 is None:
        nb = json.loads((EXT / "M3Care" / "ODIR" / "M3Care.ipynb").read_text())
        ns = {
            "torch": torch,
            "nn": nn,
            "F": F,
            "np": np,
            "math": math,
            "copy": copy,
            "Parameter": nn.Parameter,
            "Variable": torch.autograd.Variable,
            "device": torch.device("cpu"),
        }
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            try:
                tree = ast.parse("".join(cell["source"]))
            except SyntaxError:
                continue
            defs = [
                n
                for n in tree.body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                and n.name in _M3_NAMES
            ]
            if defs:
                exec(
                    compile(
                        ast.Module(body=defs, type_ignores=[]), "M3Care.ipynb", "exec"
                    ),
                    ns,
                )
        missing = _M3_NAMES - set(ns)
        assert not missing, f"not found in the M3Care notebook: {missing}"
        _M3 = ns
    return _M3


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_MUSE = None


def muse_modules():
    global _MUSE
    if _MUSE is None:
        gnn = _load_file("muse_gnn", EXT / "MUSE" / "src" / "core" / "gnn.py")
        ffn = _load_file(
            "muse_ffn", EXT / "MUSE" / "src" / "encoder" / "ffn_encoder.py"
        )
        _MUSE = (gnn.MML, ffn.FFNEncoder)
    return _MUSE


# ------------------------------------------------------------------ m3care
class M3CareOfficial(nn.Module):
    def __init__(self, dims, out_dim, pool_idx, n, hidden=32, dropout=0.5):
        super().__init__()
        ns = m3care_namespace()
        self.kernel = ns["guassian_kernel"]
        M = len(dims)
        self.M = M
        self.enc = nn.ModuleList([nn.Linear(d, hidden) for d in dims])
        self.relu, self.sigmoid = nn.ReLU(), nn.Sigmoid()
        self.dropout = nn.Dropout(p=dropout)
        self.bn = nn.BatchNorm1d(hidden)
        self.simiProj = ns["clones"](
            nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
            ),
            M,
        )
        self.eps = nn.ParameterList([nn.Parameter(torch.ones(1) + 1) for _ in range(M)])
        self.threshold = nn.Parameter(torch.ones(1) + 1)
        self.GCN = ns["clones"](ns["GraphConvolution"](hidden, hidden, bias=True), M)
        self.GCN_2 = ns["clones"](ns["GraphConvolution"](hidden, hidden, bias=True), M)
        self.weight1 = ns["clones"](nn.Linear(hidden, 1), M)
        self.weight2 = ns["clones"](nn.Linear(hidden, 1), M)
        self.token_type_embeddings = nn.Embedding(M, hidden)
        self.token_type_embeddings.apply(ns["init_weights"])
        heads = 4 if hidden % 4 == 0 else 1
        self.MM_model = ns["MM_transformer_encoder"](
            input_dim=hidden,
            d_model=hidden,
            MHD_num_head=heads,
            d_ff=hidden * 4,
            output_dim=1,
        )
        self.MM_model2 = ns["MM_transformer_encoder"](
            input_dim=hidden,
            d_model=hidden,
            MHD_num_head=1,
            d_ff=hidden * 4,
            output_dim=1,
        )
        self.proj1 = nn.Linear(hidden * M, hidden * 2)
        self.out_layer = nn.Linear(hidden * 2, out_dim)
        pool = torch.zeros(n, dtype=torch.bool)
        pool[torch.as_tensor(pool_idx)] = True
        self.register_buffer("pool", pool)

    def forward(self, batch):
        mask = batch["mask"].float()  # n x M
        h = [self.relu(e(t)) for e, t in zip(self.enc, batch["tokens"])]

        # similarity resmi: dua kernel dicampur dengan eps, dijumlah pada modality
        # bersama
        num, den = 0.0, 0.0
        for m in range(self.M):
            k1 = self.kernel(
                self.bn(self.relu(self.simiProj[m](h[m]))), kernel_mul=2.0, kernel_num=3
            )
            k2 = self.kernel(self.bn(h[m]), kernel_mul=2.0, kernel_num=3)
            km = ((1 - self.sigmoid(self.eps[m])) * k1 + self.sigmoid(self.eps[m])) * k2
            shared = mask[:, m : m + 1] * mask[:, m : m + 1].T
            num = num + km * shared
            den = den + shared
        sim = num / den.clamp(min=1)
        sim = self.relu(sim - self.sigmoid(self.threshold)[0])
        sim = sim + (sim > 0) * self.sigmoid(self.threshold)[0].detach()

        # imputation dengan dua layer gcn; donor = fit-set patient yang mengamati m,
        # tanpa patient itu sendiri supaya node fit dan test diperlakukan sama
        final = []
        not_self = 1.0 - torch.eye(len(mask))
        for m in range(self.M):
            donor = (self.pool & (mask[:, m] > 0)).float().unsqueeze(0)
            adj = sim * donor * not_self
            g = self.relu(self.GCN[m](adj, h[m]))
            g = self.relu(self.GCN_2[m](adj, g))
            w1 = torch.sigmoid(self.weight1[m](g))
            w2 = torch.sigmoid(self.weight2[m](h[m]))
            w1 = w1 / (w1 + w2)
            obs = mask[:, m : m + 1] > 0
            final.append(torch.where(obs, w1 * g + (1 - w1) * h[m], g))

        z0 = torch.stack(final, dim=1) + self.token_type_embeddings(
            torch.arange(self.M).unsqueeze(0).expand(len(mask), -1)
        )
        att_mask = torch.ones(len(mask), 1, self.M, dtype=torch.int)
        z1 = self.relu(self.MM_model(z0, att_mask))
        z2 = self.relu(self.MM_model2(z1, att_mask))
        out = self.dropout(F.relu(self.proj1(z2.flatten(1))))
        return self.out_layer(out)


def m3care_official():
    def method(ctx):
        ff = ctx.ff
        net = M3CareOfficial(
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
class MuseOfficial(nn.Module):
    def __init__(self, dims, hidden=32, dropout=0.5, ffn_layers=2, gnn_layers=2):
        super().__init__()
        MML, FFNEncoder = muse_modules()
        self.enc = nn.ModuleList(
            [
                FFNEncoder(
                    input_dim=d,
                    hidden_dim=hidden,
                    output_dim=hidden,
                    num_layers=ffn_layers,
                    dropout_prob=dropout,
                )
                for d in dims
            ]
        )
        self.mapper = nn.ModuleList([nn.Linear(hidden, hidden) for _ in dims])
        self.dropout_layer = nn.Dropout(dropout)
        self.mml = MML(
            num_modalities=len(dims),
            hidden_channels=hidden,
            normalize_embs=None,
            num_layers=gnn_layers,
            dropout=dropout,
            num_classes=1,
        )

    def embed(self, tokens, flag):
        xs = []
        for m, (enc, mp) in enumerate(zip(self.enc, self.mapper)):
            e = mp(enc(tokens[m]))
            e = e.masked_fill(~flag[:, m : m + 1], 0.0)
            xs.append(self.dropout_layer(e) if self.training else e)
        return torch.stack(xs, dim=1)  # b x M x H

    def _graph(self, x, x_flag):
        mml, b, hdim = self.mml, x.size(0), x.size(2)
        nodes = torch.cat([torch.ones(b, hdim), mml.modality_nodes], dim=0)
        ei = x_flag.nonzero().t()
        ei[1] += b
        ei = torch.cat([ei, ei.flip([0])], dim=1)
        ea = x[x_flag].repeat(2, 1)
        return mml.gnn(nodes, ea, ei)[:b]

    def loss(self, tokens, flag, y, pos_weight):
        # MML.forward resmi dengan x1..x3 digeneralisasi ke M modality
        mml = self.mml
        x, x_flag = self.embed(tokens, flag), flag
        z = self._graph(x, x_flag)
        az = self._graph(x, mml.edgedrop(x_flag.clone()))
        u = F.normalize(mml.cl_projection(z), dim=-1)
        au = F.normalize(mml.cl_projection(az), dim=-1)
        unsup = mml.unsup_ce_loss(torch.matmul(u, au.t()) * mml.tau)
        sup = mml.sup_ce_loss(
            torch.matmul(u, u.t()) * mml.tau, torch.matmul(u, au.t()) * mml.tau, y
        )
        logits = mml.classifier(z).squeeze(-1)
        cls = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        return 0.5 * unsup + 0.5 * sup + cls

    def logits(self, tokens, flag):
        x = self.embed(tokens, flag)
        return self.mml.classifier(self._graph(x, flag)).squeeze(-1)


def _muse_logits(net, batch, idx, bs=512):
    out = []
    for s in range(0, len(idx), bs):
        i = idx[s : s + bs]
        out.append(net.logits([t[i] for t in batch["tokens"]], batch["mask"][i]))
    return torch.cat(out)


def muse_official(bs=512):
    def method(ctx):
        assert ctx.out_dim == 1, "MUSE adapter supports binary tasks"
        set_seed(ctx.seed)
        batch = to_batch(ctx.ff)
        y = torch.tensor(as_2d(ctx.y)[:, 0], dtype=torch.float32)
        fit, val = np.asarray(ctx.fit_idx), np.asarray(ctx.val_idx)
        pos = float(y[fit].sum())
        pos_weight = torch.tensor((len(fit) - pos) / max(pos, 1.0))
        net = MuseOfficial(ctx.ff.dims, config.HIDDEN_DIM, config.DROPOUT)
        opt = torch.optim.Adam(
            net.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY
        )
        rng = np.random.default_rng(ctx.seed)
        best, best_state, wait = np.inf, copy.deepcopy(net.state_dict()), 0
        for _ in range(config.EPOCHS):
            net.train()
            perm = rng.permutation(fit)
            for s in range(0, len(perm), bs):
                i = perm[s : s + bs]
                if len(i) < 2:
                    continue
                opt.zero_grad()
                loss = net.loss(
                    [t[i] for t in batch["tokens"]], batch["mask"][i], y[i], pos_weight
                )
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = F.binary_cross_entropy_with_logits(
                    _muse_logits(net, batch, val), y[val], pos_weight=pos_weight
                ).item()
            if vl < best - 1e-4:
                best, best_state, wait = vl, copy.deepcopy(net.state_dict()), 0
            else:
                wait += 1
                if wait >= config.PATIENCE:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            prob = torch.sigmoid(
                _muse_logits(net, batch, np.arange(ctx.data.n))
            ).numpy()
        return {"prob": prob}

    return method
