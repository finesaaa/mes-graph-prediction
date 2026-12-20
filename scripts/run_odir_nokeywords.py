# odir-5k binary tanpa diagnostic keywords (USE_ODIR_KEYWORDS = False)
#
# keywords menurunkan label (lihat notebook 01), jadi experiment inti diulang
# hanya dengan left fundus, right fundus, dan demographics
# definisi method disalin dari notebook 02 sampai 05
# hasil ke results/nokw/ (quick mode: results/nokw/quick/), resumable
#
# jalankan dari root repo (macOS: dua env var wajib, tanpanya segfault karena
# torch dan xgboost memuat libomp yang berbeda):
#     export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#     .venv/bin/python scripts/run_odir_nokeywords.py   # penuh, sekitar 36 menit
#     MESGRAPH_QUICK=1 .venv/bin/python scripts/run_odir_nokeywords.py   # smoke test

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

# harus di-set SEBELUM mesgraph.data diimport (data.py membaca flag saat import)
config.USE_ODIR_KEYWORDS = False
config.RESULTS_DIR = ROOT / "results/nokw" / ("quick" if config.QUICK else "")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from imblearn.over_sampling import RandomOverSampler  # noqa: E402
from imblearn.under_sampling import RandomUnderSampler  # noqa: E402
from sklearn.impute import KNNImputer  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from mesgraph.data import load_task  # noqa: E402
from mesgraph.experiment import (  # noqa: E402
    iterate_folds,
    run_experiment,
    run_or_load,
    save_table,
)
from mesgraph.graph import build_graph, edge_homophily, graph_impute  # noqa: E402
from mesgraph.metrics import evaluate  # noqa: E402
from mesgraph.models import MLP, GNNClassifier, ResidualGNN  # noqa: E402
from mesgraph.pipelines import early_fusion, neural_fusion, proposed_graph  # noqa: E402
from mesgraph.preprocess import FoldFeatures  # noqa: E402
from mesgraph.splits import stratify_key  # noqa: E402
from mesgraph.training import (  # noqa: E402
    fit_predict_sklearn,
    logit,
    predict_torch,
    to_batch,
    train_torch,
)

TASK = ["odir-5k-binary"]
assert "keywords" not in load_task(TASK[0]).modality_names, "keywords masih ada"
print("modalities :", load_task(TASK[0]).modality_names)
print(
    "results dir:",
    config.RESULTS_DIR,
    "| seeds:",
    config.SEEDS,
    "| folds:",
    config.N_FOLDS,
    "| quick:",
    config.QUICK,
)


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ 02: fusion +
# ablation
def single_modality(modality):
    def method(ctx):
        k = ctx.ff.names.index(modality)
        has = ctx.ff.A[:, k] == 1
        X = ctx.ff.Z[modality]
        fit_rows, val_rows = (
            ctx.fit_idx[has[ctx.fit_idx]],
            ctx.val_idx[has[ctx.val_idx]],
        )
        best = (-1.0, None)
        for name in ["lr", "xgb", "mlp"]:
            if name in ("lr", "xgb"):
                prob = fit_predict_sklearn(
                    name, X[fit_rows], ctx.y[fit_rows], X, seed=ctx.seed
                )
            else:
                net = MLP(X.shape[1], ctx.out_dim, config.HIDDEN_DIM, config.DROPOUT)
                batch = {"x": torch.tensor(X)}
                net = train_torch(
                    net, batch, ctx.y, fit_rows, val_rows, "class_weight", seed=ctx.seed
                )
                prob = predict_torch(net, batch)
            score = evaluate(ctx.task, ctx.y[val_rows], prob[val_rows])["f1_macro"]
            if score > best[0]:
                best = (score, prob)
        return {"prob": best[1], "eval_idx": ctx.test_idx[has[ctx.test_idx]]}

    return method


def drop_modality(modality):
    def ff_fn(ctx):
        keep = [m for m in ctx.ff.names if m != modality]
        cols = [ctx.ff.names.index(m) for m in keep]
        return FoldFeatures({m: ctx.ff.Z[m] for m in keep}, ctx.ff.A[:, cols], keep)

    return ff_fn


def fusion_methods(data):
    m = {f"f0_{x}": single_modality(x) for x in data.modality_names}
    m.update(
        {
            "f2_early_xgb": early_fusion("xgb"),
            "f7_mm_transformer": neural_fusion("transformer"),
            "f8_proposed_graph": proposed_graph(),
        }
    )
    return m


def ablation_methods(data):
    m = {"full": proposed_graph()}
    m.update(
        {
            f"without_{x}": proposed_graph(ff_fn=drop_modality(x))
            for x in data.modality_names
        }
    )
    return m


# ------------------------------------------------------------------ 04: missing
# modality
def without_mask(ff):
    return FoldFeatures(ff.Z, np.ones_like(ff.A), ff.names)


def zero_fill(ctx):
    return without_mask(ctx.ff)


def mean_fill(ctx):
    ff = ctx.ff.copy()
    for k, m in enumerate(ff.names):
        has = ff.A[:, k] == 1
        fit_rows = ctx.fit_idx[has[ctx.fit_idx]]
        ff.Z[m][~has] = ff.Z[m][fit_rows].mean(axis=0)
    return without_mask(ff)


def knn_fill(ctx):
    ff = ctx.ff
    blocks = []
    for k, m in enumerate(ff.names):
        z = ff.Z[m].astype(float).copy()
        z[ff.A[:, k] == 0] = np.nan
        blocks.append(z)
    X = np.concatenate(blocks, axis=1)
    X_filled = KNNImputer(n_neighbors=config.KNN_K).fit(X[ctx.fit_idx]).transform(X)
    out, start = {}, 0
    for m, dim in zip(ff.names, ff.dims):
        out[m] = X_filled[:, start : start + dim].astype(np.float32)
        start += dim
    return without_mask(FoldFeatures(out, ff.A, ff.names))


def graph_fill(ctx):
    return without_mask(graph_impute(ctx.ff, ctx.graph("hybrid"), config.KNN_K))


def missing_methods(data):
    return {
        "m1_masking": neural_fusion("transformer", missing="mask"),
        "m2_zero_fill": neural_fusion("transformer", ff_fn=zero_fill),
        "m3_mean": neural_fusion("transformer", ff_fn=mean_fill),
        "m4_knn": neural_fusion("transformer", ff_fn=knn_fill),
        "m5_learnable_token": neural_fusion("transformer", missing="token"),
        "m6_graph_imputation": neural_fusion("transformer", ff_fn=graph_fill),
        "m7_proposed": proposed_graph(),
    }


def cosine_rows(a, b):
    return (a * b).sum(1) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8
    )


def hide_modality(ctx, k, rows):
    ff = ctx.ff.copy()
    ff.Z[ff.names[k]][rows] = 0
    ff.A[rows, k] = 0
    return ff


def fidelity(task):
    data = load_task(task)
    out = []
    for ctx in iterate_folds(data, seeds=config.SEEDS[:1]):
        for k, m in enumerate(ctx.ff.names):
            rows = ctx.test_idx[
                (ctx.ff.A[ctx.test_idx, k] == 1) & (ctx.ff.A[ctx.test_idx].sum(1) > 1)
            ]
            if len(rows) == 0:
                continue
            truth = ctx.ff.Z[m][rows]
            hidden = hide_modality(ctx, k, rows)
            hctx = type(ctx)(
                data,
                ctx.seed,
                ctx.fold,
                ctx.train_idx,
                ctx.test_idx,
                ctx.fit_idx,
                ctx.val_idx,
                hidden,
            )
            graph = build_graph(
                hidden,
                data.y,
                ctx.fit_idx,
                "hybrid",
                config.HYBRID_LAMBDA,
                config.KNN_K,
            )
            imputed = {
                "mean": mean_fill(hctx).Z[m][rows],
                "knn": knn_fill(hctx).Z[m][rows],
                "graph": graph_impute(hidden, graph, config.KNN_K).Z[m][rows],
            }
            for name, z in imputed.items():
                out.append(
                    {
                        "task": task,
                        "modality": m,
                        "fold": ctx.fold,
                        "method": name,
                        "cosine": cosine_rows(z, truth).mean(),
                    }
                )
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 05: imputation x
# imbalance
def resample_key(y_rows):
    return stratify_key(y_rows, min_count=10)


def random_oversampling(ctx, ff, y, fit_idx):
    idx, _ = RandomOverSampler(random_state=ctx.seed).fit_resample(
        fit_idx.reshape(-1, 1), resample_key(y[fit_idx])
    )
    return ff, y, fit_idx, idx.ravel()


def random_undersampling(ctx, ff, y, fit_idx):
    idx, _ = RandomUnderSampler(random_state=ctx.seed).fit_resample(
        fit_idx.reshape(-1, 1), resample_key(y[fit_idx])
    )
    return ff, y, fit_idx, idx.ravel()


def combined_methods(data):
    return {
        "c1_mask": proposed_graph(impute=False, imbalance="none"),
        "c2_mask+over": proposed_graph(
            impute=False, imbalance="none", prepare=random_oversampling
        ),
        "c3_mask+under": proposed_graph(
            impute=False, imbalance="none", prepare=random_undersampling
        ),
        "c4_mask+weight": proposed_graph(impute=False, imbalance="class_weight"),
        "c5_impute": proposed_graph(impute=True, imbalance="none"),
        "c6_impute+over": proposed_graph(
            impute=True, imbalance="none", prepare=random_oversampling
        ),
        "c7_impute+under": proposed_graph(
            impute=True, imbalance="none", prepare=random_undersampling
        ),
        "c8_impute+weight": proposed_graph(impute=True, imbalance="class_weight"),
    }


# ----------------------------------------------------- 03: weighting, quality, graph
# usage
def weighting_methods(data):
    return {
        "w0_naive": proposed_graph(scheme="naive"),
        "w1_equal": proposed_graph(scheme="equal"),
        "w2_correlation": proposed_graph(scheme="correlation"),
        "w3_hybrid": proposed_graph(scheme="hybrid"),
    }


def random_homophily(y, fit_idx, target_idx, k, seed):
    rng = np.random.default_rng(seed)
    src = rng.choice(fit_idx, size=(len(target_idx), k))
    return edge_homophily(np.stack([src.ravel(), np.repeat(target_idx, k)]), y)


def graph_quality(task, schemes=("naive", "equal", "correlation", "hybrid")):
    data = load_task(task)
    rows = []
    for ctx in iterate_folds(data):
        complete = ctx.ff.A.all(axis=1)
        groups = {
            "all": ctx.test_idx,
            "complete": ctx.test_idx[complete[ctx.test_idx]],
            "incomplete": ctx.test_idx[~complete[ctx.test_idx]],
        }
        for scheme in schemes:
            g = ctx.graph(scheme)
            for gname, nodes in groups.items():
                rows.append(
                    {
                        "task": task,
                        "seed": ctx.seed,
                        "fold": ctx.fold,
                        "scheme": scheme,
                        "test_group": gname,
                        "homophily": edge_homophily(g.edge_index, data.y, nodes),
                    }
                )
        rows.append(
            {
                "task": task,
                "seed": ctx.seed,
                "fold": ctx.fold,
                "scheme": "random",
                "test_group": "all",
                "homophily": random_homophily(
                    data.y, ctx.fit_idx, ctx.test_idx, config.KNN_K, ctx.seed
                ),
            }
        )
    return pd.DataFrame(rows)


def train_gnn(ctx, conv):
    batch = to_batch(ctx.ff, ctx.graph("hybrid"))
    net = GNNClassifier(
        batch["x"].shape[1], ctx.out_dim, conv, config.HIDDEN_DIM, config.DROPOUT
    )
    net = train_torch(
        net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed
    )
    return net, batch


def graph_only(conv):
    def method(ctx):
        net, batch = train_gnn(ctx, conv)
        return {"prob": predict_torch(net, batch)}

    return method


def graph_augmented(conv):
    def method(ctx):
        net, batch = train_gnn(ctx, conv)
        net.eval()
        with torch.no_grad():
            h = net.embed(batch).numpy()
        X = np.concatenate([ctx.ff.concat(with_mask=True), h], axis=1)
        return {
            "prob": fit_predict_sklearn(
                "xgb", X[ctx.fit_idx], ctx.y[ctx.fit_idx], X, seed=ctx.seed
            )
        }

    return method


def base_xgb_logit(ctx, n_inner=5):
    if "base_logit" in ctx.cache:
        return ctx.cache["base_logit"]
    X, fit = ctx.ff.concat(with_mask=True), ctx.fit_idx
    prob = np.asarray(
        fit_predict_sklearn("xgb", X[fit], ctx.y[fit], X, seed=ctx.seed), dtype=float
    )
    skf = StratifiedKFold(n_inner, shuffle=True, random_state=ctx.seed)
    for tr, te in skf.split(fit, stratify_key(ctx.y[fit], min_count=n_inner)):
        prob[fit[te]] = fit_predict_sklearn(
            "xgb", X[fit[tr]], ctx.y[fit[tr]], X[fit[te]], seed=ctx.seed
        )
    ctx.cache["base_logit"] = logit(prob)
    return ctx.cache["base_logit"]


def residual_correction(conv):
    def method(ctx):
        batch = to_batch(ctx.ff, ctx.graph("hybrid"), base_logit=base_xgb_logit(ctx))
        net = ResidualGNN(
            batch["x"].shape[1], ctx.out_dim, conv, config.HIDDEN_DIM, config.DROPOUT
        )
        torch.nn.init.zeros_(net.head.weight)
        torch.nn.init.zeros_(net.head.bias)
        net = train_torch(
            net, batch, ctx.y, ctx.fit_idx, ctx.val_idx, "class_weight", seed=ctx.seed
        )
        return {"prob": predict_torch(net, batch)}

    return method


def graph_methods(data):
    return {
        "g0_xgb": early_fusion("xgb"),
        "g1_gcn": graph_only("gcn"),
        "g3_gat": graph_only("gat"),
        "g4_xgb+gcn": graph_augmented("gcn"),
        "g6_xgb+gat": graph_augmented("gat"),
        "g7_residual_gcn": residual_correction("gcn"),
        "g8_residual_gat": residual_correction("gat"),
    }


# ----------------------------------------------------- run (urut prioritas, resumable)
steps = [
    ("02_fusion", lambda: run_experiment("02_fusion", fusion_methods, tasks=TASK)),
    (
        "02_modality_ablation",
        lambda: run_experiment("02_modality_ablation", ablation_methods, tasks=TASK),
    ),
    (
        "04_missing_modality",
        lambda: run_experiment("04_missing_modality", missing_methods, tasks=TASK),
    ),
    (
        "04_imputation_fidelity",
        lambda: save_table(
            run_or_load("04_imputation_fidelity.csv", lambda: fidelity(TASK[0]))
            .pivot_table(index=["task", "modality"], columns="method", values="cosine")
            .round(4),
            "04_imputation_fidelity_summary.csv",
        ),
    ),
    (
        "05_combined",
        lambda: run_experiment("05_combined", combined_methods, tasks=TASK),
    ),
    (
        "03_weighting",
        lambda: run_experiment("03_weighting", weighting_methods, tasks=TASK),
    ),
    (
        "03_graph_quality",
        lambda: save_table(
            run_or_load("03_graph_quality.csv", lambda: graph_quality(TASK[0]))
            .pivot_table(
                index=["task", "scheme"],
                columns="test_group",
                values="homophily",
                aggfunc="mean",
            )
            .round(4),
            "03_graph_quality_summary.csv",
        ),
    ),
    (
        "03_graph_utilization",
        lambda: run_experiment("03_graph_utilization", graph_methods, tasks=TASK),
    ),
]
t0 = time.time()
for name, fn in steps:
    stamp(f"START {name}")
    t = time.time()
    fn()
    stamp(
        f"DONE  {name} in {(time.time() - t) / 60:.1f} min "
        f"(total {(time.time() - t0) / 60:.1f} min)"
    )
stamp("ALL DONE")
