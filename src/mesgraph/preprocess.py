# preprocessing per fold: dari raw modality menjadi embedding z_i^m
#
# semua transformer (imputer, scaler, pca, vectorizer) di-fit hanya pada fit set
# dan hanya pada patient yang modality-nya available (anti-leakage)

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import EMB_DIM


@dataclass
class FoldFeatures:
    Z: dict  # modality -> (n, d_m) float32, baris unavailable = 0
    A: np.ndarray  # (n, M) availability matrix (1 = available)
    names: list  # urutan modality

    def copy(self):
        return FoldFeatures(
            {m: z.copy() for m, z in self.Z.items()}, self.A.copy(), list(self.names)
        )

    @property
    def dims(self):
        return [self.Z[m].shape[1] for m in self.names]

    # early fusion: concatenation embedding semua modality (+ availability mask)
    def concat(self, with_mask=True):
        blocks = [self.Z[m] for m in self.names]
        if with_mask:
            blocks.append(self.A.astype(np.float32))
        return np.concatenate(blocks, axis=1).astype(np.float32)


# text modality: bag-of-words (vocabulary hanya dari fit set), svd jika dimensinya besar
def _encode_text(x, rows, fit_av, seed):
    vec = CountVectorizer(binary=True, token_pattern=r"[a-z][a-z\-]+")
    vec.fit(x[fit_av])
    x_vec = vec.transform(x[rows]).astype(np.float32)

    if x_vec.shape[1] > EMB_DIM:
        svd = TruncatedSVD(n_components=EMB_DIM, random_state=seed)
        svd.fit(vec.transform(x[fit_av]))
        return svd.transform(x_vec)
    return x_vec.toarray()


# tabular / embedding: median imputation + missing indicator, scaling, pca jika besar
def _encode_numeric(x, rows, fit_av, seed):
    x = np.asarray(x, dtype=np.float64)

    # buang kolom yang seluruhnya nan di fit set
    keep = ~np.isnan(x[fit_av]).all(axis=0)
    x = x[:, keep]

    imputer = SimpleImputer(strategy="median", add_indicator=True).fit(x[fit_av])
    x_fit = imputer.transform(x[fit_av])
    scaler = StandardScaler().fit(x_fit)
    x_scaled = np.nan_to_num(scaler.transform(imputer.transform(x[rows])))

    # pca untuk modality berdimensi tinggi -> embedding EMB_DIM dimensi
    if x_scaled.shape[1] > EMB_DIM:
        pca = PCA(n_components=min(EMB_DIM, len(fit_av) - 1), random_state=seed)
        pca.fit(np.nan_to_num(scaler.transform(x_fit)))
        x_scaled = pca.transform(x_scaled)
    return x_scaled


# fit encoder pada fit_rows yang available, lalu transform semua baris yang available
def _encode_modality(x, kind, avail, fit_rows, seed):
    rows = np.where(avail)[0]
    fit_av = np.intersect1d(fit_rows, rows)

    if kind == "text":
        encoded = _encode_text(x, rows, fit_av, seed)
    else:
        encoded = _encode_numeric(x, rows, fit_av, seed)

    out = np.zeros((len(x), encoded.shape[1]), dtype=np.float32)
    out[rows] = encoded
    return out


# embedding semua modality untuk satu fold
def build_fold_features(data, fit_idx, seed=0):
    Z = {
        m: _encode_modality(
            data.modalities[m], data.kinds[m], data.available[m], fit_idx, seed
        )
        for m in data.modality_names
    }
    return FoldFeatures(Z=Z, A=data.availability_matrix(), names=data.modality_names)


# patient dengan semua modality available (dipakai untuk m0 / c0)
def complete_case_mask(ff):
    return ff.A.all(axis=1)
