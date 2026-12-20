# kontrol missing rate buatan: subset pasien lengkap lalu hapus modality secara acak
# (MCAR)

import copy

import numpy as np


# subset PatientData pada index tertentu
def subset(data, idx):
    idx = np.asarray(idx)
    out = copy.copy(data)
    out.patient_ids = data.patient_ids[idx]
    out.modalities = {m: x[idx] for m, x in data.modalities.items()}
    out.available = {m: a[idx] for m, a in data.available.items()}
    out.y = data.y[idx]
    out.time = None if data.time is None else data.time[idx]
    out.event = None if data.event is None else data.event[idx]
    return out


# pasien yang memiliki semua modality
def complete_subset(data):
    keep = data.availability_matrix().all(axis=1)
    return subset(data, np.where(keep)[0])


# hapus tiap modality (kecuali protected) dengan probabilitas `rate` secara independen
# per pasien
# modality protected tidak pernah dihapus, jadi setiap pasien tetap memiliki satu
# modality
def inject_missing(data, rate, protected, seed=12345):
    rng = np.random.default_rng(seed)
    out = copy.copy(data)
    out.modalities = {m: x.copy() for m, x in data.modalities.items()}
    out.available = {m: a.copy() for m, a in data.available.items()}
    for m in data.modality_names:
        if m in protected:
            continue
        drop = rng.random(data.n) < rate
        out.available[m][drop] = False
        x = out.modalities[m]
        if x.dtype.kind == "f":
            x[drop] = np.nan
    return out
