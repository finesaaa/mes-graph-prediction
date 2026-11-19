"""preprocessing per fold: dari raw modality menjadi embedding z_i^m.

semua transformer (imputer, scaler, pca, vectorizer) di-fit hanya pada fit set
dan hanya pada patient yang modality-nya available (anti-leakage protocol).
"""

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import EMB_DIM


@dataclass
class FoldFeatures:
    Z: dict          # modality -> (n, d_m) float32; baris unavailable = 0
    A: np.ndarray    # (n, M) availability matrix (1 = available)
    names: list      # urutan modality

    def copy(self):
        return FoldFeatures({m: z.copy() for m, z in self.Z.items()}, self.A.copy(), list(self.names))

    @property
    def dims(self):
        return [self.Z[m].shape[1] for m in self.names]

    def concat(self, with_mask=True):
        # early fusion: concatenation embedding semua modality (+ availability mask jika diminta)
        blocks = [self.Z[m] for m in self.names]
        if with_mask:
            blocks.append(self.A.astype(np.float32))
        return np.concatenate(blocks, axis=1).astype(np.float32)


def _encode_modality(x, kind, avail, fit_rows, seed):
    """fit encoder pada fit_rows yang available, lalu transform semua baris yang available."""
    rows = np.where(avail)[0]
    fit_av = np.intersect1d(fit_rows, rows)
    out = np.zeros((len(x), 1), dtype=np.float32)

    # text modality: bag-of-words (vocabulary hanya dari fit set) lalu svd jika dimensinya besar
    if kind == "text":
        vec = CountVectorizer(binary=True, token_pattern=r"[a-z][a-z\-]+")
        vec.fit(x[fit_av])
        xv = vec.transform(x[rows]).astype(np.float32)
        if xv.shape[1] > EMB_DIM:
            svd = TruncatedSVD(n_components=EMB_DIM, random_state=seed).fit(vec.transform(x[fit_av]))
            xv = svd.transform(xv)
        else:
            xv = xv.toarray()
        out = np.zeros((len(x), xv.shape[1]), dtype=np.float32)
        out[rows] = xv
        return out

    x = np.asarray(x, dtype=np.float64)

    # missing feature value: median imputation + missing indicator, di-fit pada fit set
    keep = ~np.isnan(x[fit_av]).all(axis=0)  # buang kolom yang seluruhnya nan di fit set
    x = x[:, keep]
    imputer = SimpleImputer(strategy="median", add_indicator=True).fit(x[fit_av])
    xi = imputer.transform(x[rows])

    # standardization
    scaler = StandardScaler().fit(imputer.transform(x[fit_av]))
    xs = np.nan_to_num(scaler.transform(xi))

    # pca untuk modality berdimensi tinggi -> embedding EMB_DIM dimensi
    if xs.shape[1] > EMB_DIM:
        n_comp = min(EMB_DIM, len(fit_av) - 1)
        pca = PCA(n_components=n_comp, random_state=seed)
        pca.fit(np.nan_to_num(scaler.transform(imputer.transform(x[fit_av]))))
        xs = pca.transform(xs)

    out = np.zeros((len(x), xs.shape[1]), dtype=np.float32)
    out[rows] = xs
    return out


def build_fold_features(data, fit_idx, seed=0):
    """embedding semua modality untuk satu fold."""
    Z = {}
    for m in data.modality_names:
        Z[m] = _encode_modality(data.modalities[m], data.kinds[m], data.available[m], fit_idx, seed)
    return FoldFeatures(Z=Z, A=data.availability_matrix(), names=data.modality_names)


def complete_case_mask(ff):
    """patient dengan semua modality available (dipakai untuk m0 / c0)."""
    return ff.A.all(axis=1)
