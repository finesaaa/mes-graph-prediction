# patient-level graph construction
#
# notasi:
# - a_i^m  : availability modality m untuk patient i
# - s_ij^m : cosine similarity embedding modality m
# - e_ij   : edge score gabungan dari modality yang available di kedua patient (M_ij)
#
# anti-leakage: neighbor setiap node hanya dipilih dari pool (fit set), jadi
# validation/test node hanya "membaca" training patient dan test patient
# tidak saling terhubung

from dataclasses import dataclass

import numpy as np

EPS = 1e-8


# r_m: rata-rata |pearson correlation| antara dimensi embedding modality m dan target
# dihitung hanya pada fit set dan patient yang modality m-nya available
# multilabel -> dirata-rata lintas label
def modality_correlation(ff, y, fit_idx):
    Y = np.asarray(y, dtype=float)
    Y = Y[:, None] if Y.ndim == 1 else Y
    r = np.zeros(len(ff.names))

    for k, m in enumerate(ff.names):
        rows = fit_idx[ff.A[fit_idx, k] == 1]
        z, t = ff.Z[m][rows].astype(float), Y[rows]
        z = (z - z.mean(0)) / (z.std(0) + EPS)
        t = (t - t.mean(0)) / (t.std(0) + EPS)
        corr = (z.T @ t) / max(len(rows), 1)  # (d_m, L)
        r[k] = np.nanmean(np.abs(corr)) if corr.size else 0.0
    return r


def _cosine(z):
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    z_norm = z / np.maximum(norm, EPS)
    return (z_norm @ z_norm.T).astype(np.float32)


# modality klinis untuk cpm: "clinical" jika ada, selain itu "demographics" (odir-5k)
def clinical_modality(ff):
    for name in ("clinical", "demographics"):
        if name in ff.names:
            return name
    raise ValueError("tidak ada modality klinis untuk cpm")


# clinical phenotype matching: w_ij = exp(-d_ij^2 / (2 * median(d^2)))
# d = jarak euclidean embedding klinis; median heuristic dihitung pada pasangan di pool
# saja
def clinical_phenotype_matching(ff, pool_idx=None):
    z = ff.Z[clinical_modality(ff)].astype(np.float64)
    sq = (z**2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * z @ z.T, 0)
    pool = np.arange(len(z)) if pool_idx is None else np.asarray(pool_idx)
    sub = d2[np.ix_(pool, pool)]
    med = np.median(sub[np.triu_indices(len(pool), 1)])
    return np.exp(-d2 / (2 * max(med, EPS))).astype(np.float32)


# min-max normalisasi ke [0, 1], opsional hanya memakai entri valid
def _minmax(e, valid=None):
    v = e[valid] if valid is not None else e[np.isfinite(e)]
    lo, hi = float(v.min()), float(v.max())
    return (e - lo) / max(hi - lo, EPS)


# e_ij untuk semua pasangan patient
# scheme:
# - "equal"       : rata-rata s_ij^m pada M_ij (availability-aware edge)
# - "correlation" : bobot w_m = |r_m| / sum_{m' in M_ij} |r_m'|
# - "hybrid"      : w_m = lam / |M_ij| + (1 - lam) * |r_m| / sum |r_m'|
# - "naive"       : baseline non-availability-aware, cosine pada concatenation
# zero-filled
# - "cpm"         : clinical phenotype matching, gaussian rbf pada modality klinis
# (selalu available)
# - "mes_cpm"     : lam * minmax(e_equal) + (1 - lam) * minmax(e_cpm)
# pasangan tanpa modality bersama (|M_ij| = 0) diberi -inf (tidak boleh jadi edge)
def similarity_matrix(ff, scheme="hybrid", r=None, lam=0.5, pool_idx=None):
    if scheme == "naive":
        return _cosine(ff.concat(with_mask=False))
    if scheme == "cpm":
        return clinical_phenotype_matching(ff, pool_idx)

    n, M = ff.A.shape
    r = np.ones(M) if r is None else np.abs(np.asarray(r, dtype=float))
    num_eq = np.zeros((n, n), np.float32)
    num_corr = np.zeros((n, n), np.float32)
    count = np.zeros((n, n), np.float32)
    r_sum = np.zeros((n, n), np.float32)

    for k, m in enumerate(ff.names):
        a = ff.A[:, k].astype(np.float32)
        shared = np.outer(a, a)  # 1 jika modality m available di patient i dan j
        s = (
            _cosine(ff.Z[m]) * shared
        )  # s_ij^m hanya untuk pasangan yang share modality m
        num_eq += s
        num_corr += r[k] * s
        count += shared
        r_sum += r[k] * shared

    e_equal = num_eq / np.maximum(count, 1)
    e_corr = num_corr / np.maximum(r_sum, EPS)

    if scheme == "equal":
        e = e_equal
    elif scheme == "correlation":
        e = e_corr
    elif scheme == "hybrid":
        e = lam * e_equal + (1 - lam) * e_corr
    elif scheme == "mes_cpm":
        # pasangan tanpa modality bersama tidak punya bukti mes -> skor mes 0 setelah
        # normalisasi
        mes = np.where(count > 0, _minmax(e_equal, count > 0), 0.0)
        cpm = _minmax(clinical_phenotype_matching(ff, pool_idx))
        return (lam * mes + (1 - lam) * cpm).astype(np.float32)
    else:
        raise ValueError(scheme)

    e[count == 0] = -np.inf
    return e


@dataclass
class PatientGraph:
    edge_index: np.ndarray  # (2, E): baris 0 = source (neighbor), baris 1 = target
    edge_weight: np.ndarray  # (E,)
    E: np.ndarray  # similarity matrix penuh (n, n), dipakai lagi oleh graph imputation
    pool_idx: np.ndarray


# A_ij = e_ij jika j termasuk top-k(i) di dalam pool, selain itu 0
# self-loop dan normalisasi adjacency ditambahkan oleh layer gnn (gcnconv),
# jadi di sini hanya edge antar patient yang dibuat
def knn_graph(E, pool_idx, k):
    n = E.shape[0]
    pool_idx = np.asarray(pool_idx)
    S = E[:, pool_idx].copy()

    # node di pool tidak boleh memilih dirinya sendiri sebagai neighbor
    for col, p in enumerate(pool_idx):
        S[p, col] = -np.inf

    k = min(k, len(pool_idx) - 1)
    top = np.argpartition(-S, kth=k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    cols = top.reshape(-1)
    w = S[rows, cols]
    is_finite = np.isfinite(w)
    src, dst, w = pool_idx[cols[is_finite]], rows[is_finite], w[is_finite]

    # edge weight harus positif untuk gcn, similarity negatif di-clip
    w = np.clip(w, 1e-4, None).astype(np.float32)
    return np.stack([src, dst]).astype(np.int64), w


# pipeline lengkap: r_m (fit set) -> e_ij -> knn adjacency
def build_graph(ff, y, pool_idx, scheme="hybrid", lam=0.5, k=10, r=None):
    if r is None and scheme in ("correlation", "hybrid"):
        r = modality_correlation(ff, y, pool_idx)
    E = similarity_matrix(ff, scheme=scheme, r=r, lam=lam, pool_idx=pool_idx)
    edge_index, edge_weight = knn_graph(E, pool_idx, k)
    return PatientGraph(edge_index, edge_weight, E, np.asarray(pool_idx))


# graph-based missing-modality imputation
# untuk patient i dengan modality m missing:
#   z_i^m = sum_j e_ij z_j^m / sum_j e_ij
# j = top-k patient di pool yang punya modality m, diurutkan berdasarkan e_ij
# (dihitung dari modality yang dimiliki bersama)
# availability mask A tidak diubah, jadi model tetap tahu mana yang hasil imputation
def graph_impute(ff, graph, k=10):
    out = ff.copy()
    pool = graph.pool_idx

    for c, m in enumerate(ff.names):
        missing = np.where(ff.A[:, c] == 0)[0]
        donors = pool[ff.A[pool, c] == 1]
        if len(missing) == 0 or len(donors) == 0:
            continue

        n_top = min(k, len(donors))
        S = graph.E[np.ix_(missing, donors)]
        top = np.argpartition(-S, kth=n_top - 1, axis=1)[:, :n_top]
        w = np.take_along_axis(S, top, axis=1)
        w = np.where(np.isfinite(w), np.clip(w, 1e-4, None), 0.0)

        # patient tanpa modality bersama dengan donor -> fallback ke rata-rata donor
        w[w.sum(1) == 0] = 1.0
        w = w / w.sum(1, keepdims=True)
        out.Z[m][missing] = np.einsum("ik,ikd->id", w, ff.Z[m][donors][top])
    return out


# graph quality: proporsi edge yang menghubungkan patient dengan label sama
# multilabel -> label dianggap sama jika vektor labelnya identik
def edge_homophily(edge_index, y, target_nodes=None):
    src, dst = edge_index
    if target_nodes is not None:
        keep = np.isin(dst, target_nodes)
        src, dst = src[keep], dst[keep]

    y = np.asarray(y)
    is_same = (y[src] == y[dst]) if y.ndim == 1 else (y[src] == y[dst]).all(axis=1)
    return float(is_same.mean()) if len(is_same) else np.nan
