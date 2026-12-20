# fidelity imputation: sembunyikan modality pada test patient yang memilikinya, impute,
# bandingkan dengan embedding sebenarnya (cosine dan rmse pada ruang yang sudah
# di-encode)
#
# jalankan dari root repo:
#     .venv/bin/python scripts/run_impute_fidelity.py

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mesgraph import config  # noqa: E402
from mesgraph.data import load_task  # noqa: E402
from mesgraph.experiment import iterate_folds  # noqa: E402
from mesgraph.graph import build_graph  # noqa: E402
from mesgraph.impute_graph import IMPUTERS  # noqa: E402

OUT = ROOT / "results/impute" / ("quick" if config.QUICK else "")
OUT.mkdir(parents=True, exist_ok=True)
TASKS = ["mmist-ccrcc-ct-mri", "mmist-ccrcc-ct-mri-full618"]


def cosine(a, b):
    num = (a * b).sum(1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / np.maximum(den, 1e-8)


rows = []
for task in TASKS:
    data = load_task(task)
    for ctx in iterate_folds(data):
        ff = ctx.ff
        for c, m in enumerate(ff.names):
            hide = ctx.test_idx[ff.A[ctx.test_idx, c] == 1]
            if m == "clinical" or len(hide) < 3:
                continue
            truth = ff.Z[m][hide].copy()
            ffh = ff.copy()
            ffh.A[hide, c] = 0
            ffh.Z[m][hide] = 0.0
            graph = build_graph(ffh, ctx.y, ctx.fit_idx, "hybrid")
            donors = ctx.fit_idx[ffh.A[ctx.fit_idx, c] == 1]
            preds = {"donor_mean": np.tile(ffh.Z[m][donors].mean(0), (len(hide), 1))}
            for name, fn in IMPUTERS.items():
                preds[name] = fn(ffh, graph).Z[m][hide]
            for name, p in preds.items():
                rows.append(
                    {
                        "task": data.name,
                        "seed": ctx.seed,
                        "fold": ctx.fold,
                        "modality": m,
                        "imputer": name,
                        "n_hidden": len(hide),
                        "cosine": float(np.nanmean(cosine(truth, p))),
                        "rmse": float(np.sqrt(np.mean((truth - p) ** 2))),
                    }
                )
df = pd.DataFrame(rows)
df.to_csv(OUT / "06_fidelity.csv", index=False)
print(
    df.groupby(["task", "modality", "imputer"])[["cosine", "rmse"]]
    .mean()
    .round(3)
    .to_string()
)
