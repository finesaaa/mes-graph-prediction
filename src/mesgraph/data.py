# data loader per dataset
#
# setiap loader mengembalikan PatientData: satu baris = satu patient
# dua jenis missing dibedakan secara eksplisit:
# - missing modality     -> available[m][i] == False, seluruh baris modality diisi nan
# - missing feature value -> nan di dalam modality yang available

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .config import DATA_DIR, USE_ODIR_KEYWORDS

ODIR_LABELS = list("NDGCAHMO")

UPENN_GROUPS = {
    "mri_structural": ["T1", "T1GD", "T2", "FLAIR"],
    "mri_dti": ["DTI_AD", "DTI_FA", "DTI_RD", "DTI_TR"],
    "mri_dsc": ["DSC_PH", "DSC_PSR", "DSC_ap-rCBV"],
}
UPENN_REGIONS = ["ED", "ET", "NC"]  # edema, enhancing tumor, necrotic core


@dataclass
class PatientData:
    name: str
    task: str  # "binary" atau "multilabel"
    patient_ids: np.ndarray
    modalities: dict  # nama modality -> array (n, d), text modality -> array of str
    available: dict  # nama modality -> bool array (n,)
    kinds: dict  # nama modality -> "tabular" | "embedding" | "text"
    feature_names: dict
    y: np.ndarray  # (n,) untuk binary, (n, L) untuk multilabel
    label_names: list
    time: Optional[np.ndarray] = None  # survival time (hari), untuk c-index
    event: Optional[np.ndarray] = None  # survival event (1 = death)
    notes: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.patient_ids)

    @property
    def modality_names(self):
        return list(self.modalities.keys())

    # matrix (n, M) berisi 1 jika modality tersedia
    def availability_matrix(self):
        return np.stack(
            [self.available[m] for m in self.modality_names], axis=1
        ).astype(int)


# transformasi stateless untuk fitur radiomics yang heavy-tailed (misalnya energy ~1e8)
def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


# label 12-month overall survival
# death dalam 12 bulan = 1, alive lewat 12 bulan = 0, censored sebelum 12 bulan = nan
def os12_label(event, time_days):
    event = np.asarray(event, dtype=float)
    time_days = np.asarray(time_days, dtype=float)
    label = np.full(len(event), np.nan)
    label[(event == 1) & (time_days <= 365)] = 1
    label[time_days > 365] = 0
    return label


# ---------------------------------------------------------------- mmist-ccrcc


# rata-rata semua file embedding Med3D (512-d) milik tiap pasien, nan jika pasien tidak
# punya file
def _mean_med3d(root, folder, ids):
    files = {}
    for f in sorted((root / folder).glob("*.npz")):
        files.setdefault(f.stem.rsplit("-", 1)[0], []).append(f)
    x = np.full((len(ids), 512), np.nan, dtype=np.float32)
    for i, pid in enumerate(ids):
        if pid in files:
            x[i] = np.mean(
                [np.load(f)["arr_0"].reshape(-1) for f in files[pid]], axis=0
            )
    return x


# med3d: tambahkan embedding Med3D CT dan MRI resmi MMIST sebagai modality baru
# label: "os12" (label dari survival_os.csv, censored dibuang) atau "released"
# (vital_status_12 bawaan, 618 pasien, death = 0 pada file bawaan)
# clingen: hanya modality clinical dan genomic (tanpa wsi, ct, mri)
# clin_source: tambah kolom ke-15 pada clinical, yaitu asal cohort (1 = TCGA, 0 = CPTAC)
# dari prefix case_id
# kolom ini asumsi, karena data hanya memuat 14 kolom klinis non-label
def load_mmist(med3d=(), label="os12", clingen=False, clin_source=False):
    root = DATA_DIR / "mmist-ccrcc"
    clin = pd.read_csv(root / "clinical+genomic_split.csv")
    surv = pd.read_csv(root / "survival" / "survival_os.csv")
    wsi_files = pd.read_csv(root / "WSI_patientfiles.csv")
    ct = pd.read_csv(root / "ct-seg" / "ccrcc_ct_seg_features.csv")

    # label os12 diturunkan dari survival_os.csv, bukan dari vital_status_12
    # (vital_status_12 bawaan pakai 1 = alive dan tidak membedakan censoring)
    df = clin.merge(
        surv[["case_id", "OS_event", "OS_time_days"]], on="case_id", how="left"
    )
    df["os12"] = os12_label(df["OS_event"], df["OS_time_days"])
    if label == "released":
        df["os12"] = (df["vital_status_12"] == 0).astype(float)
    n_before = len(df)
    df = df[df["os12"].notna()].reset_index(drop=True)
    ids = df["case_id"].to_numpy()

    # clinical: kode -1 berarti unknown -> missing feature value
    clin_cols = [
        "gender",
        "age_diag",
        "grade",
        "cancer_history",
        "ajcc_path_tumor_pt",
        "ajcc_path_nodes_pn",
        "ajcc_clin_metastasis_cm",
        "ajcc_path_metastasis_pm",
        "ajcc_path_tumor_stage",
        "race_Asian",
        "race_Black or African American",
        "race_Hispanic or Latino",
        "race_White",
        "race_other",
    ]
    x_clin = df[clin_cols].astype(float).replace(-1, np.nan).to_numpy()

    # genomic: -1 berarti tidak ada data sequencing -> missing modality
    gen_cols = ["VHL_mutation", "PBMR1_mutation", "TTN_mutation"]
    x_gen = df[gen_cols].astype(float).to_numpy()
    gen_avail = (x_gen != -1).all(axis=1)
    x_gen[~gen_avail] = np.nan

    # wsi: satu embedding 1024-d per patient sesuai file di WSI_patientfiles.csv
    wsi_map = dict(zip(wsi_files["case_id"], wsi_files["chosen_exam"]))
    x_wsi = np.full((len(df), 1024), np.nan, dtype=np.float32)
    for i, pid in enumerate(ids):
        path = root / "wsi-features" / str(wsi_map.get(pid, ""))
        if path.is_file():
            x_wsi[i] = np.load(path)["arr_0"].reshape(-1)
    wsi_avail = ~np.isnan(x_wsi).all(axis=1)

    # ct-seg: available jika segmentasi ginjal tidak kosong
    ct_cols = [
        c for c in ct.columns if c not in ("key", "case", "seg_failed", "kidney_empty")
    ]
    ct_ok = (
        ct[~ct["kidney_empty"] & ~ct["seg_failed"]]
        .drop_duplicates("case")
        .set_index("case")
    )
    x_ct = ct_ok.reindex(ids)[ct_cols].to_numpy(dtype=float)
    ct_avail = np.asarray(pd.Series(ids).isin(ct_ok.index))

    modalities = {"clinical": x_clin, "genomic": x_gen, "wsi": x_wsi, "ct": x_ct}
    available = {
        "clinical": np.ones(len(df), bool),
        "genomic": gen_avail,
        "wsi": wsi_avail,
        "ct": ct_avail,
    }
    kinds = {
        "clinical": "tabular",
        "genomic": "tabular",
        "wsi": "embedding",
        "ct": "tabular",
    }
    names = {
        "clinical": clin_cols,
        "genomic": gen_cols,
        "wsi": [f"wsi_{k}" for k in range(1024)],
        "ct": ct_cols,
    }
    for m, folder in (("ct_med3d", "ct-features"), ("mri_med3d", "mri-features")):
        if m in med3d:
            x = _mean_med3d(root, folder, ids)
            modalities[m] = x
            available[m] = ~np.isnan(x).all(axis=1)
            kinds[m] = "embedding"
            names[m] = [f"{m}_{k}" for k in range(512)]

    if clin_source:
        src = np.array([str(i).startswith("TCGA") for i in ids], dtype=float)
        modalities["clinical"] = np.column_stack([modalities["clinical"], src])
        names["clinical"] = names["clinical"] + ["source_tcga"]
    if clingen:
        keep = ("clinical", "genomic")
        modalities = {m: modalities[m] for m in keep}
        available = {m: available[m] for m in keep}
        kinds = {m: kinds[m] for m in keep}
        names = {m: names[m] for m in keep}

    suffix = (
        ("-" + "-".join(med3d) if med3d else "")
        + ("-clingen" if clingen else "")
        + ("-src" if clin_source else "")
        + ("-full618" if label == "released" else "")
    )
    return PatientData(
        name="mmist-ccrcc" + suffix,
        task="binary",
        patient_ids=ids,
        modalities=modalities,
        available=available,
        kinds=kinds,
        feature_names=names,
        y=df["os12"].to_numpy(dtype=int),
        label_names=["os12_death"],
        time=df["OS_time_days"].to_numpy(float),
        event=df["OS_event"].to_numpy(float),
        notes={
            "n_before_label_filter": n_before,
            "official_split": df["Split"].to_numpy(),
            "vital_status_12": df["vital_status_12"].to_numpy(),
        },
    )


# ---------------------------------------------------------------- upenn-gbm


# deceased pakai Survival_from_surgery_days_UPDATED, alive/lost pakai Survival_Censor
def _upenn_survival(clin):
    days = pd.to_numeric(clin["Survival_from_surgery_days_UPDATED"], errors="coerce")
    censor = pd.to_numeric(clin["Survival_Censor"], errors="coerce")
    status = clin["Survival_Status"]
    event = np.where(
        status == "Deceased",
        1.0,
        np.where(status.isin(["Alive", "Lost to Follow-up"]), 0.0, np.nan),
    )
    time = np.where(event == 1, days, censor)
    return event, time


def load_upenn():
    root = DATA_DIR / "upenn-gbm"
    clin = pd.read_csv(root / "UPENN-GBM_clinical_info_v2.1.csv")

    # patient id = bagian sebelum suffix timepoint, hanya scan baseline (_11) yang
    # dipakai
    clin["pid"] = clin["ID"].str.rsplit("_", n=1).str[0]
    clin["timepoint"] = clin["ID"].str.rsplit("_", n=1).str[1]
    n_scans = len(clin)
    clin = clin[clin["timepoint"] == "11"].drop_duplicates("pid").reset_index(drop=True)

    event, time = _upenn_survival(clin)
    clin["os12"] = os12_label(event, time)
    clin["event"], clin["time"] = event, time
    n_before = len(clin)
    clin = clin[clin["os12"].notna()].reset_index(drop=True)
    ids = clin["pid"].to_numpy()
    n = len(clin)

    # clinical: gender, age, kps, extent of resection ("Not Available" -> missing
    # feature value)
    kps = pd.to_numeric(clin["KPS"], errors="coerce")
    gtr = clin["GTR_over90percent"].map({"Y": 1.0, "N": 0.0})
    x_clin = np.column_stack(
        [
            (clin["Gender"] == "M").astype(float),
            clin["Age_at_scan_years"].astype(float),
            kps,
            gtr,
        ]
    )

    # molecular: idh1 dan mgmt, available jika minimal satu marker diketahui
    idh1 = clin["IDH1"].map({"Mutated": 1.0, "Wildtype": 0.0})
    mgmt = clin["MGMT"].map({"Methylated": 1.0, "Unmethylated": 0.0})
    x_mol = np.column_stack([idh1, mgmt])
    mol_avail = ~np.isnan(x_mol).all(axis=1)
    x_mol[~mol_avail] = np.nan

    modalities = {"clinical": x_clin, "molecular": x_mol}
    available = {"clinical": np.ones(n, bool), "molecular": mol_avail}
    feature_names = {
        "clinical": ["male", "age", "kps", "gtr_over90"],
        "molecular": ["idh1_mutated", "mgmt_methylated"],
    }

    # radiomics captk per kelompok sekuens mri, region ET/NC yang tidak ada -> missing
    # feature value
    for group, sequences in UPENN_GROUPS.items():
        blocks, names, avail = [], [], np.zeros(n, bool)
        for seq in sequences:
            for region in UPENN_REGIONS:
                file = f"Radiomic_Features_CaPTk_automaticsegm_{seq}_{region}.csv"
                f = pd.read_csv(root / "captk" / file)
                pid = f["SubjectID"].str.rsplit("_", n=1).str[0]
                f = f.drop(columns="SubjectID").set_index(pid)
                f = f[~f.index.duplicated()].reindex(ids)
                if region == "ED":
                    # edema selalu ada jika sekuens tersedia, jadi jadi penanda
                    # availability
                    avail |= f.notna().any(axis=1).to_numpy()
                blocks.append(_signed_log(f.to_numpy(dtype=float)))
                names += list(f.columns)

        x = np.concatenate(blocks, axis=1)
        x[~avail] = np.nan
        modalities[group], available[group], feature_names[group] = x, avail, names

    kinds = {m: ("embedding" if m.startswith("mri") else "tabular") for m in modalities}
    return PatientData(
        name="upenn-gbm",
        task="binary",
        patient_ids=ids,
        modalities=modalities,
        available=available,
        kinds=kinds,
        feature_names=feature_names,
        y=clin["os12"].to_numpy(dtype=int),
        label_names=["os12_death"],
        time=clin["time"].to_numpy(float),
        event=clin["event"].to_numpy(float),
        notes={"n_scans": n_scans, "n_baseline_before_label_filter": n_before},
    )


# ---------------------------------------------------------------- odir-5k


def load_odir(task="binary"):
    root = DATA_DIR / "odir-5k"
    df = pd.read_excel(root / "data.xlsx")
    emb = np.load(root / "emb_resnet50.npz")
    emb_index = {name: k for k, name in enumerate(emb["names"])}
    ids = df["ID"].to_numpy()
    n = len(df)

    # fundus embedding resnet50 2048-d, foto tanpa embedding -> missing modality
    modalities, available = {}, {}
    for side, col in [("left_fundus", "Left-Fundus"), ("right_fundus", "Right-Fundus")]:
        x = np.full((n, emb["X"].shape[1]), np.nan, dtype=np.float32)
        rows = df[col].map(emb_index)
        has = rows.notna().to_numpy()
        x[has] = emb["X"][rows[has].astype(int).to_numpy()]
        modalities[side], available[side] = x, has

    # demographics: age dan sex
    modalities["demographics"] = np.column_stack(
        [df["Patient Age"].astype(float), (df["Patient Sex"] == "Male").astype(float)]
    )
    available["demographics"] = np.ones(n, bool)
    feature_names = {
        "left_fundus": [f"l_{k}" for k in range(2048)],
        "right_fundus": [f"r_{k}" for k in range(2048)],
        "demographics": ["age", "male"],
    }
    kinds = {
        "left_fundus": "embedding",
        "right_fundus": "embedding",
        "demographics": "tabular",
    }

    # diagnostic keywords: gabungan keyword mata kiri dan kanan sebagai text modality
    if USE_ODIR_KEYWORDS:
        text = (
            "left: "
            + df["Left-Diagnostic Keywords"].astype(str)
            + " ; right: "
            + df["Right-Diagnostic Keywords"].astype(str)
        )
        modalities["keywords"] = text.to_numpy(dtype=object)
        available["keywords"] = np.ones(n, bool)
        kinds["keywords"] = "text"
        feature_names["keywords"] = []

    if task == "binary":
        # normal = 1, abnormal = 0 (konsisten untuk semua eksperimen)
        y, label_names = df["N"].to_numpy(dtype=int), ["normal"]
    else:
        y, label_names = df[ODIR_LABELS].to_numpy(dtype=int), ODIR_LABELS

    return PatientData(
        name=f"odir-5k-{task}",
        task=task,
        patient_ids=ids,
        modalities=modalities,
        available=available,
        kinds=kinds,
        feature_names=feature_names,
        y=y,
        label_names=label_names,
        notes={
            "image_names": df[["Left-Fundus", "Right-Fundus"]].to_numpy(),
            "keywords_left": df["Left-Diagnostic Keywords"].to_numpy(),
            "keywords_right": df["Right-Diagnostic Keywords"].to_numpy(),
        },
    )


# entry point tunggal: nama task -> PatientData
def load_task(name):
    if name == "mmist-ccrcc":
        return load_mmist()
    if name.startswith("mmist-ccrcc-"):
        parts = name.split("-")[2:]
        med3d = tuple(
            m for m in ("ct_med3d", "mri_med3d") if m.replace("_med3d", "") in parts
        )
        return load_mmist(
            med3d=med3d,
            label="released" if "full618" in parts else "os12",
            clingen="clingen" in parts,
            clin_source="src" in parts,
        )
    if name == "upenn-gbm":
        return load_upenn()
    if name == "odir-5k-binary":
        return load_odir("binary")
    if name == "odir-5k-multilabel":
        return load_odir("multilabel")
    raise ValueError(f"unknown task: {name}")
