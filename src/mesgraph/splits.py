# patient-level split: stratified k-fold + inner validation split

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


# binary -> label itu sendiri
# multilabel -> label powerset, kombinasi yang jarang digabung jadi "rare"
# supaya stratifiedkfold tetap valid
def stratify_key(y, min_count=10):
    y = np.asarray(y)
    if y.ndim == 1:
        return y

    key = pd.Series(["".join(map(str, row)) for row in y])
    counts = key.value_counts()
    key[key.map(counts) < min_count] = "rare"
    return key.to_numpy()


# satu baris = satu patient, jadi split ini otomatis per patient id
def patient_folds(data, seed, n_folds):
    assert len(np.unique(data.patient_ids)) == data.n, "patient id harus unik"

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    key = stratify_key(data.y)
    return list(skf.split(np.zeros(data.n), key))


# bagi training fold jadi fit set (training) dan validation set (early stopping,
# threshold)
def split_fit_val(train_idx, y, seed, val_size):
    key = stratify_key(np.asarray(y)[train_idx])
    fit_idx, val_idx = train_test_split(
        train_idx, test_size=val_size, random_state=seed, stratify=key
    )
    return np.sort(fit_idx), np.sort(val_idx)
