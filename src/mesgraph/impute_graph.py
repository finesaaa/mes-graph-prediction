# varian imputation graph untuk missing modality (training-free)
#
# neighmean : rata-rata berbobot e_ij dari top-k donor di pool (graph_impute di
# graph.py)
# onehop    : rata-rata tanpa bobot dari tetangga langsung di graph kNN yang memiliki
# modality tersebut
# diffusion : feature propagation multi-hop, nilai yang diamati di-reset di tiap iterasi
#
# semua varian hanya memakai pasien fit set sebagai sumber, dan tidak memakai label
# availability mask A tidak diubah

import numpy as np

from .graph import graph_impute


def _in_neighbors(graph, n):
    src, dst = graph.edge_index
    nbrs = [[] for _ in range(n)]
    wts = [[] for _ in range(n)]
    for s, d, w in zip(src, dst, graph.edge_weight):
        nbrs[d].append(s)
        wts[d].append(w)
    return nbrs, wts


# rata-rata tetangga langsung yang memiliki modality m, tanpa bobot
# pasien tanpa tetangga yang memilikinya -> fallback ke neighmean
def graph_impute_onehop(ff, graph, k=10):
    base = graph_impute(ff, graph, k)
    out = ff.copy()
    nbrs, _ = _in_neighbors(graph, ff.A.shape[0])
    for c, m in enumerate(ff.names):
        for i in np.where(ff.A[:, c] == 0)[0]:
            have = [j for j in nbrs[i] if ff.A[j, c] == 1]
            out.Z[m][i] = ff.Z[m][have].mean(0) if have else base.Z[m][i]
    return out


# feature propagation: X <- W X dengan W = adjacency kNN ter-normalisasi baris,
# entri yang diamati dikembalikan ke nilai asli di tiap iterasi
# pasien yang tidak terjangkau tetap pada nilai awal (0 = mean pada ruang yang sudah
# di-scale)
def graph_impute_diffusion(ff, graph, steps=10):
    n = ff.A.shape[0]
    nbrs, wts = _in_neighbors(graph, n)
    W = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        if nbrs[i]:
            w = np.asarray(wts[i], dtype=np.float32)
            W[i, nbrs[i]] = w / w.sum()

    out = ff.copy()
    for c, m in enumerate(ff.names):
        obs = ff.A[:, c] == 1
        if obs.all() or not obs.any():
            continue
        x = ff.Z[m].copy()
        x[~obs] = 0.0
        for _ in range(steps):
            x = W @ x
            x[obs] = ff.Z[m][obs]
        out.Z[m][~obs] = x[~obs]
    return out


IMPUTERS = {
    "neighmean": graph_impute,
    "onehop": graph_impute_onehop,
    "diffusion": graph_impute_diffusion,
}
