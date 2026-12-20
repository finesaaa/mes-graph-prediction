# neural model untuk fusion dan graph experiments
#
# semua model menerima satu `batch` dict (full-batch training):
# - "x"           : (n, D) concatenation embedding (+ mask)
# - "tokens"      : list tensor (n, d_m), satu per modality
# - "mask"        : (n, M) availability (1 = available)
# - "edge_index", "edge_weight" : patient graph
# - "base_logit"  : (n, L) logit model dasar (residual correction)

import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, batch):
        return self.net(batch["x"])


# proyeksi setiap modality ke token berdimensi sama
# missing="mask"  -> token modality yang missing di-mask (tidak diperhatikan attention)
# missing="token" -> token modality yang missing diganti learnable missing token (m5)
class ModalityTokenizer(nn.Module):
    def __init__(self, dims, d, missing="mask"):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(dm, d) for dm in dims])
        self.modality_emb = nn.Parameter(torch.zeros(len(dims), d))
        self.missing = missing
        if missing == "token":
            self.missing_token = nn.Parameter(torch.randn(len(dims), d) * 0.02)

    def forward(self, tokens, mask):
        h = torch.stack([p(t) for p, t in zip(self.proj, tokens)], dim=1)
        h = h + self.modality_emb
        if self.missing == "token":
            m = mask.unsqueeze(-1).float()
            h = m * h + (1 - m) * self.missing_token.unsqueeze(0)
            mask = torch.ones_like(mask)
        return h, mask.bool()


# joint fusion f6: setiap modality token melakukan cross-attention ke modality lain
class CrossAttentionFusion(nn.Module):
    def __init__(self, dims, out_dim, d=64, heads=4, dropout=0.3, missing="mask"):
        super().__init__()
        self.tok = ModalityTokenizer(dims, d, missing)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, out_dim))
        self.M = len(dims)

    def encode(self, batch):
        h, mask = self.tok(batch["tokens"], batch["mask"])

        # token tidak boleh attend ke dirinya sendiri (cross, bukan self) dan ke
        # modality missing
        eye = torch.eye(self.M, dtype=torch.bool, device=h.device)
        block = eye.unsqueeze(0) | ~mask.unsqueeze(1)  # (n, M, M), true = diblok

        # patient dengan satu modality: query boleh attend ke dirinya sendiri (hindari
        # softmax nan)
        is_empty = block.all(-1, keepdim=True)
        block = torch.where(is_empty, ~mask.unsqueeze(1), block)
        block = block.repeat_interleave(self.attn.num_heads, dim=0)

        out, _ = self.attn(h, h, h, attn_mask=block)
        h = self.norm(h + out)

        # pooling: rata-rata token modality yang available
        w = mask.float().unsqueeze(-1)
        return (h * w).sum(1) / w.sum(1).clamp(min=1)

    def forward(self, batch):
        return self.head(self.encode(batch))


# joint fusion f7: [cls] + modality token -> transformer encoder (self-attention)
class MultimodalTransformer(nn.Module):
    def __init__(
        self, dims, out_dim, d=64, heads=4, layers=2, dropout=0.3, missing="mask"
    ):
        super().__init__()
        self.tok = ModalityTokenizer(dims, d, missing)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, out_dim)

    def forward(self, batch):
        h, mask = self.tok(batch["tokens"], batch["mask"])
        cls = self.cls.expand(h.shape[0], -1, -1)
        h = torch.cat([cls, h], dim=1)
        pad = torch.cat(
            [torch.zeros_like(mask[:, :1]), ~mask], dim=1
        )  # true = diabaikan
        return self.head(self.encoder(h, src_key_padding_mask=pad)[:, 0])


def make_conv(kind, d_in, d_out):
    if kind == "gcn":
        # pakai edge_weight, self-loop + normalisasi otomatis
        return GCNConv(d_in, d_out)
    if kind == "sage":
        # mean aggregation, edge_weight tidak dipakai
        return SAGEConv(d_in, d_out)
    if kind == "gat":
        # edge_weight masuk sebagai edge attribute
        return GATConv(d_in, d_out, heads=1, edge_dim=1)
    raise ValueError(kind)


class GraphEncoder(nn.Module):
    def __init__(self, d_in, hidden=64, conv="gcn", layers=2, dropout=0.3):
        super().__init__()
        self.kind = conv
        self.convs = nn.ModuleList(
            [make_conv(conv, d_in if i == 0 else hidden, hidden) for i in range(layers)]
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_weight):
        for conv in self.convs:
            if self.kind == "gcn":
                h = conv(h, edge_index, edge_weight)
            elif self.kind == "gat":
                h = conv(h, edge_index, edge_weight.unsqueeze(-1))
            else:
                h = conv(h, edge_index)
            h = self.drop(torch.relu(h))
        return h


# graph-only model g1-g3: node feature = concatenation embedding + mask (tanpa label)
class GNNClassifier(nn.Module):
    def __init__(self, in_dim, out_dim, conv="gcn", hidden=64, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout)
        )
        self.gnn = GraphEncoder(hidden, hidden, conv, dropout=dropout)
        self.head = nn.Linear(hidden, out_dim)

    def embed(self, batch):
        return self.gnn(self.inp(batch["x"]), batch["edge_index"], batch["edge_weight"])

    def forward(self, batch):
        return self.head(self.embed(batch))


# residual correction g7-g8: logit akhir = base logit (xgboost) + graph residual
class ResidualGNN(GNNClassifier):
    def forward(self, batch):
        return batch["base_logit"] + self.head(self.embed(batch))


# g9: cross-attention fusion -> gnn, prediksi dari [fusion embedding, graph embedding]
class CrossAttentionGNN(nn.Module):
    def __init__(self, dims, out_dim, conv="gcn", hidden=64, dropout=0.3):
        super().__init__()
        self.fusion = CrossAttentionFusion(dims, out_dim, d=hidden, dropout=dropout)
        self.gnn = GraphEncoder(hidden, hidden, conv, dropout=dropout)
        self.head = nn.Linear(2 * hidden, out_dim)

    def forward(self, batch):
        h = self.fusion.encode(batch)
        g = self.gnn(h, batch["edge_index"], batch["edge_weight"])
        return self.head(torch.cat([h, g], dim=1))


# proposed model (f8 / m7 / c8)
# 1. modality-specific encoder per modality
# 2. availability-aware gating: modality available -> bobot 1, hasil graph imputation
#    -> bobot learnable sigmoid(alpha_m), missing tanpa imputation -> bobot 0 (masking)
# 3. fusion: concatenation encoding yang sudah di-gate -> linear layer, concatenation
#    dipakai (bukan rata-rata) supaya modality informatif tidak terencerkan
# 4. gnn pada availability-aware multimodal embedding similarity graph
# 5. head dari [patient embedding, graph embedding, availability mask]
class ProposedGraphModel(nn.Module):
    def __init__(
        self, dims, out_dim, conv="gcn", hidden=64, dropout=0.3, imputed=False
    ):
        super().__init__()
        self.enc = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(dm, hidden), nn.ReLU(), nn.Dropout(dropout))
                for dm in dims
            ]
        )
        self.alpha = nn.Parameter(torch.zeros(len(dims)))
        self.imputed = imputed
        self.fuse = nn.Sequential(
            nn.Linear(len(dims) * hidden, hidden), nn.ReLU(), nn.Dropout(dropout)
        )
        self.gnn = GraphEncoder(hidden, hidden, conv, dropout=dropout)
        self.head = nn.Linear(2 * hidden + len(dims), out_dim)

    def embed(self, batch):
        mask = batch["mask"].float()
        h = torch.stack(
            [e(t) for e, t in zip(self.enc, batch["tokens"])], dim=1
        )  # (n, M, hidden)
        gate = mask + (1 - mask) * torch.sigmoid(self.alpha) if self.imputed else mask
        z = self.fuse((h * gate.unsqueeze(-1)).flatten(1))
        return z, mask

    def forward(self, batch):
        z, mask = self.embed(batch)
        g = self.gnn(z, batch["edge_index"], batch["edge_weight"])
        return self.head(torch.cat([z, g, mask], dim=1))


# early fusion neural ala MeD-3D: encoder MLP per modality -> concatenation ->
# classifier MLP
# use_mask=True menambahkan availability mask ke concatenation (modifikasi)
class MeD3DFusion(nn.Module):
    def __init__(self, dims, out_dim, emb=128, hidden=128, dropout=0.5, use_mask=False):
        super().__init__()
        self.use_mask = use_mask
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(d, emb), nn.ReLU(), nn.Dropout(dropout))
            for d in dims
        )
        in_dim = emb * len(dims) + (len(dims) if use_mask else 0)
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, batch):
        parts = [enc(tok) for enc, tok in zip(self.encoders, batch["tokens"])]
        if self.use_mask:
            parts.append(batch["mask"].float())
        return self.head(torch.cat(parts, dim=1))
