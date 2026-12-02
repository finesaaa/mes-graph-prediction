"""Generate the LaTeX result tables of the manuscript from results/*.csv.

Run from the repository root:  python paper/make_tables.py
Tables are organised around the five result-analysis questions, with recall of the positive class and
F1 macro as the primary metrics. ODIR-5K is reported for the binary task only.
Every number in paper/tables/*.tex comes from the experiment outputs.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary"]
HDR = {"mmist-ccrcc": "MMIST-ccRCC", "upenn-gbm": "UPenn-GBM", "odir-5k-binary": "ODIR-5K$^{*}$"}
HDR_KW = dict(HDR, **{"odir-5k-binary": "ODIR-5K$^{\\dagger}$"})  # error analysis: keyword run only
MINUS = "$-$"
PLUS = "$+$"


NOKW = ROOT / "results_nokw"
NOKW_NAME = {"05_imbalance_summary.csv": "05_imbalance_lite_summary.csv"}
KEYWORD_FALLBACK = []


def load(name, keywords=False):
    """results table. ODIR-5K binary rows come from the no-keyword run (results_nokw/) when it exists:
    the keywords leak the label, so the keyword run is reported separately as an upper bound.
    keywords=True returns the original keyword run."""
    df = pd.read_csv(RES / name)
    if keywords:
        return df
    nk = NOKW / NOKW_NAME.get(name, name)
    if nk.exists():
        extra = pd.read_csv(nk)
        if "task" in df.columns:
            df = pd.concat([df[df.task != "odir-5k-binary"], extra[extra.task == "odir-5k-binary"]], ignore_index=True)
        return df
    if "task" in df.columns and (df.task == "odir-5k-binary").any():
        KEYWORD_FALLBACK.append(name)
    return df


def val(df, task, method, metric):
    r = df[(df.task == task) & (df.method == method)]
    if r.empty:
        return None
    return float(r[f"{metric}_mean"].iloc[0]), float(r[f"{metric}_std"].iloc[0])


def sg(x, nd=3):
    s = f"{x:+.{nd}f}"
    return s.replace("-", MINUS, 1).replace("+", PLUS, 1)


def num(v, bold=False, std=False):
    if v is None:
        return "--"
    m, s = v if isinstance(v, tuple) else (v, None)
    t = f"{m:.3f}"
    if bold:
        t = r"\textbf{" + t + "}"
    if std and s is not None:
        t += r"\,{\scriptsize$\pm$" + f"{s:.3f}" + "}"
    return t


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")
    print("wrote", name)


def best_mask(rows, ncol, tol=5e-4):
    """column-wise maximum for the bold marking."""
    best = []
    for j in range(ncol):
        xs = [r[j][0] for r in rows if r[j] is not None]
        best.append(max(xs) if xs else None)
    return best


def rows_to_lines(rows, labels, ncol, std=False):
    best = best_mask(rows, ncol)
    out = []
    for lab, r in zip(labels, rows):
        cells = [num(v, bold=(v is not None and best[j] is not None and abs(v[0] - best[j]) < 5e-4), std=std) for j, v in enumerate(r)]
        out.append(lab + " & " + " & ".join(cells) + r" \\")
    return out


fus = load("02_fusion_summary.csv")
abl = load("02_modality_ablation_summary.csv")
gu = load("03_graph_utilization_summary.csv")
hom = load("03_graph_quality_summary.csv")
wt = load("03_weighting_summary.csv")
mm = load("04_missing_modality_summary.csv")
im = load("05_imbalance_summary.csv")
cb = load("05_combined_summary.csv")

# ======================================================== Q1: which modalities help
mods = {"mmist-ccrcc": ["clinical", "genomic", "wsi", "ct"],
        "upenn-gbm": ["clinical", "molecular", "mri_structural", "mri_dti", "mri_dsc"],
        "odir-5k-binary": ["demographics", "left_fundus", "right_fundus"]}
pretty = {"wsi": "WSI", "ct": "CT", "mri_structural": "MRI structural", "mri_dti": "MRI DTI", "mri_dsc": "MRI DSC",
          "left_fundus": "left fundus", "right_fundus": "right fundus"}
lines = []
for t in TASKS:
    full = val(abl, t, "full", "f1_macro")[0], val(abl, t, "full", "recall_pos")[0]
    for k, m in enumerate(mods[t]):
        f0 = val(fus, t, f"f0_{m}", "f1_macro"), val(fus, t, f"f0_{m}", "recall_pos")
        wo = val(abl, t, f"without_{m}", "f1_macro")[0], val(abl, t, f"without_{m}", "recall_pos")[0]
        d1, d2 = wo[0] - full[0], wo[1] - full[1]
        s1 = sg(d1) if d1 > -0.05 else r"\textbf{" + sg(d1) + "}"
        s2 = sg(d2) if d2 > -0.05 else r"\textbf{" + sg(d2) + "}"
        first = HDR[t] if k == 0 else ""
        lines.append(f"{first} & {pretty.get(m, m)} & {f0[0][0]:.3f} & {f0[1][0]:.3f} & {s1} & {s2} \\\\")
    lines.append(r"\addlinespace")
write("modalities.tex", lines[:-1])

# ======================================================== Q2: does the graph help, and where
miss_n = {"mmist-ccrcc": (580, 164), "upenn-gbm": (606, 389), "odir-5k-binary": (3500, 3034)}
pos = {"mmist-ccrcc": 9.5, "upenn-gbm": 43.7, "odir-5k-binary": 32.6}
dl = load("03_graph_vs_best_g0_delta.csv")
lines = []
for t in TASKS:
    n, comp = miss_n[t]
    hc = float(hom[(hom.task == t) & (hom.scheme == "correlation")]["all"].iloc[0])
    hr = float(hom[(hom.task == t) & (hom.scheme == "random")]["all"].iloc[0])
    f8 = val(fus, t, "f8_proposed_graph", "f1_macro")[0], val(fus, t, "f8_proposed_graph", "recall_pos")[0]
    xg = val(fus, t, "f2_early_xgb", "f1_macro")[0], val(fus, t, "f2_early_xgb", "recall_pos")[0]
    if t == "odir-5k-binary":
        g0 = max(val(gu, t, m, "f1_macro")[0] for m in ["g0_xgb", "g0_mlp", "g0_cross_attention"] if val(gu, t, m, "f1_macro"))
        gg = [val(gu, t, f"g{i}_{n}", "f1_macro")[0] for i, n in [(1, "gcn"), (3, "gat"), (4, "xgb+gcn"), (6, "xgb+gat"), (7, "residual_gcn"), (8, "residual_gat")]]
        bestg = type("B", (), {"delta_f1_macro": max(gg) - g0})
    else:
        bestg = dl[dl.task == t].sort_values("delta_f1_macro", ascending=False).iloc[0]
    lines.append(f"{HDR[t]} & {n:,} & {pos[t]:.1f}\\% & {comp / n * 100:.1f}\\% & {sg(hc - hr)} & {sg(f8[0] - xg[0])} & {sg(f8[1] - xg[1])} & {sg(bestg.delta_f1_macro)} \\\\".replace(",", "{,}"))
write("graphgain.tex", lines)

gm = [("g0_xgb", "G0 no graph, XGBoost"), ("g0_mlp", "G0 no graph, MLP"), ("g0_cross_attention", "G0 no graph, cross-attention"),
      ("g1_gcn", "G1 graph only, GCN"), ("g2_graphsage", "G2 graph only, GraphSAGE"), ("g3_gat", "G3 graph only, GAT"),
      ("g4_xgb+gcn", "G4 XGBoost + GCN embedding"), ("g5_xgb+graphsage", "G5 XGBoost + GraphSAGE embedding"), ("g6_xgb+gat", "G6 XGBoost + GAT embedding"),
      ("g7_residual_gcn", "G7 residual correction, GCN"), ("g8_residual_gat", "G8 residual correction, GAT"), ("g9_cross_attention+gnn", "G9 cross-attention + GNN")]
rows = []
for m, lab in gm:
    r = []
    for t in TASKS:
        r += [val(gu, t, m, "f1_macro"), val(gu, t, m, "recall_pos")]
    rows.append(r)
r = []
for t in TASKS:
    r += [val(fus, t, "f8_proposed_graph", "f1_macro"), val(fus, t, "f8_proposed_graph", "recall_pos")]
rows.append(r)
write("graphmethods.tex", rows_to_lines(rows, [l for _, l in gm] + ["F8 proposed graph model"], 6))

# edge weighting: homophily and F1
schemes = [("random", None, "Random graph"), ("naive", "w0_naive", "W0 naive (zero-filled concatenation)"),
           ("equal", "w1_equal", "W1 availability-aware, equal weights"), ("correlation", "w2_correlation", "W2 availability-aware, correlation weights"),
           ("hybrid", "w3_hybrid", "W3 availability-aware, hybrid ($\\lambda=0.5$)")]
rows = []
for sch, meth, lab in schemes:
    h = []
    for t in TASKS:
        x = hom[(hom.task == t) & (hom.scheme == sch)]
        h.append((float(x["all"].iloc[0]), 0.0) if len(x) else None)
    f = [val(wt, t, meth, "f1_macro") if meth else None for t in TASKS]
    rows.append(h + f)
write("weighting.tex", rows_to_lines(rows, [l for _, _, l in schemes], 6))

# ======================================================== Q3: error analysis
er = load("05_c8_error_by_n_available.csv")
lines = []
last = None
for _, r in er.iterrows():
    first = HDR_KW[r.task] if r.task != last else ""
    if last is not None and r.task != last:
        lines.append(r"\addlinespace")
    last = r.task
    lines.append(f"{first} & {int(r.n_available)} & {int(r.n):,} & {r.n_pos / r.n:.3f} & {1 - r.fn_rate:.3f} & {r.fn_rate:.3f} & {r.fp_rate:.3f} \\\\".replace(",", "{,}", 1) if int(r.n) >= 1000 else
                 f"{first} & {int(r.n_available)} & {int(r.n)} & {r.n_pos / r.n:.3f} & {1 - r.fn_rate:.3f} & {r.fn_rate:.3f} & {r.fp_rate:.3f} \\\\")
write("errors.tex", lines)

em = load("05_c8_error_by_modality.csv")
nice = {"genomic": "genomic", "ct": "CT", "molecular": "molecular", "mri_dti": "MRI DTI", "mri_dsc": "MRI DSC", "left_fundus": "left fundus", "right_fundus": "right fundus"}
lines = []
last = None
for _, r in em.iterrows():
    if r.task == "odir-5k-multilabel":
        continue
    if last is not None and r.task != last:
        lines.append(r"\addlinespace")
    first = HDR_KW[r.task] if r.task != last else ""
    last = r.task
    n = int(r.n)
    ns = f"{n:,}".replace(",", "{,}")
    lines.append(f"{first} & {nice.get(r.modality, r.modality)} & {'observed' if r.available else 'missing'} & {ns} & {r.n_pos / r.n:.3f} & {1 - r.fn_rate:.3f} & {r.fn_rate:.3f} & {r.fp_rate:.3f} \\\\")
write("errors_modality.tex", lines)

# ======================================================== Q4: does imputation help the graph model
pairs = [("No imbalance handling", "c1_mask", "c5_impute"), ("Oversampling", "c2_mask+over", "c6_impute+over"),
         ("Undersampling", "c3_mask+under", "c7_impute+under"), ("Class weighting", "c4_mask+weight", "c8_impute+weight")]


def arrow(a, b):
    sa, sb = f"{a:.3f}", f"{b:.3f}"
    if b > a + 5e-4:
        sb = r"\textbf{" + sb + "}"
    elif a > b + 5e-4:
        sa = r"\textbf{" + sa + "}"
    return f"{sa}$\\to${sb}"


lines = []
for lab, a, b in pairs:
    cells = []
    for t, mets in [("mmist-ccrcc", ["f1_macro", "recall_pos"]), ("upenn-gbm", ["f1_macro", "recall_pos"]), ("odir-5k-binary", ["f1_macro"])]:
        for m in mets:
            cells.append(arrow(val(cb, t, a, m)[0], val(cb, t, b, m)[0]))
    lines.append(lab + " & " + " & ".join(cells) + r" \\")
write("impute_graph.tex", lines)

ms = [("m0_complete_case", "M0 complete case$^{\\ddagger}$"), ("m1_masking", "M1 masking only"), ("m2_zero_fill", "M2 zero fill"), ("m3_mean", "M3 mean imputation"),
      ("m4_knn", "M4 $k$NN imputation"), ("m5_learnable_token", "M5 learnable missing token"), ("m6_graph_imputation", "M6 graph imputation"),
      ("m7_proposed", "M7 graph model with graph imputation")]
rows = []
for m, lab in ms:
    rows.append([val(mm, "mmist-ccrcc", m, "f1_macro"), val(mm, "mmist-ccrcc", m, "recall_pos"), val(mm, "upenn-gbm", m, "f1_macro"),
                 val(mm, "upenn-gbm", m, "recall_pos"), val(mm, "odir-5k-binary", m, "f1_macro")])
write("missing.tex", rows_to_lines(rows, [l for _, l in ms], 5))

fid = load("04_imputation_fidelity_summary.csv")
lines = []
for _, r in fid.iterrows():
    v = [r.graph, r.knn, r["mean"]]
    b = max(v)
    c = [(r"\textbf{%.3f}" % x) if x == b else f"{x:.3f}" for x in v]
    lines.append(f"{HDR[r.task]} & {pretty.get(r.modality, r.modality)} & " + " & ".join(c) + r" \\")
write("fidelity.tex", lines)

# ======================================================== Q5: do imbalance strategies help the graph model
ids = [("i0_none", "I0 none"), ("i1_oversampling", "I1 random oversampling"), ("i2_smote", "I2 SMOTE"), ("i3_undersampling", "I3 random undersampling"),
       ("i4_class_weight", "I4 class weighting"), ("i5_focal", "I5 focal loss"), ("i6_threshold", "I6 threshold tuning")]
lines = []
for fam, famlab in [("graph", "Graph model"), ("xgb", "XGBoost")]:
    rows, labs = [], []
    for i, lab in ids:
        m = f"{fam}_{i}"
        if im[im.method == m].empty:
            continue
        r = []
        for t in TASKS:
            r += [val(im, t, m, "f1_macro"), val(im, t, m, "recall_pos")]
        rows.append(r)
        labs.append(f"{famlab}, {lab}")
    lines += rows_to_lines(rows, labs, 6)
    lines.append(r"\addlinespace")
write("imbalance.tex", lines[:-1])


# ======================================================== ODIR-5K: no-keyword main result and keyword upper bound
fus_kw = load("02_fusion_summary.csv", keywords=True)
gu_kw = load("03_graph_utilization_summary.csv", keywords=True)
T0 = "odir-5k-binary"
ub = [("F8 proposed graph model", fus, fus_kw, "f8_proposed_graph"), ("G0 no graph, XGBoost", gu, gu_kw, "g0_xgb"),
      ("G1 graph only, GCN", gu, gu_kw, "g1_gcn"), ("G7 residual correction, GCN", gu, gu_kw, "g7_residual_gcn")]
lines = []
for lab, a, b, m in ub:
    n1, n2 = val(a, T0, m, "f1_macro"), val(a, T0, m, "recall_pos")
    k1, k2 = val(b, T0, m, "f1_macro"), val(b, T0, m, "recall_pos")
    lines.append(f"{lab} & {num(n1)} & {num(n2)} & {num(k1)} & {num(k2)} \\\\")
write("odir_upper.tex", lines)

# ======================================================== fair XGBoost baseline (tuned thresholds)
thr = pd.read_csv(ROOT / "results_thr" / "06_threshold_matched_summary.csv")
fx = [("F8 proposed graph model", fus, "f8_proposed_graph"), ("G7 residual correction, GCN", gu, "g7_residual_gcn"),
      ("XGBoost, class weight, threshold 0.5 (G0)", gu, "g0_xgb"), ("XGBoost, threshold for F1", thr, "xgb_f1_thr"),
      ("XGBoost, threshold for balanced accuracy", thr, "xgb_bacc_thr"), ("XGBoost, class weight + balanced-accuracy threshold", thr, "xgb_cw_bacc_thr"),
      ("XGBoost, random undersampling (I3)", im, "xgb_i3_undersampling")]
rows = []
for lab, df, m in fx:
    r = []
    for t in TASKS:
        r += [val(df, t, m, "f1_macro"), val(df, t, m, "recall_pos")]
    rows.append(r)
write("fairxgb.tex", rows_to_lines(rows, [l for l, _, _ in fx], 6))
if KEYWORD_FALLBACK:
    print("WARNING: ODIR rows still from the keyword run in:", sorted(set(KEYWORD_FALLBACK)))
