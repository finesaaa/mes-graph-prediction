# baseline paper dijalankan ulang di split dan label kita
#
# - 08_mmist_early_fusion : early fusion ala MMIST-ccRCC (Mota et al.), encoder per
# modality,
#                           agregasi mean atau cat, opsional reconstruction loss
# - 08_odir_cnn           : fine-tuning CNN end-to-end ala OIA-ODIR, ResNet-50 bersama
# untuk
# mata kiri dan kanan, fusi SUM, label binary normal (tanpa keyword)
# hasil ke results/extra/ (quick mode: results/extra/quick/), resumable per step
#
# catatan: CNN hanya seed 0 x 5 fold (15 fold terlalu berat untuk fine-tuning gambar)
#
# jalankan dari root repo (macOS: dua env var di bawah wajib):
#     export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
#     .venv/bin/python scripts/run_paper_baselines.py
#     MESGRAPH_QUICK=1 .venv/bin/python scripts/run_paper_baselines.py   # smoke test

import copy
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from mesgraph import config  # noqa: E402

# harus di-set SEBELUM mesgraph.data diimport
config.USE_ODIR_KEYWORDS = False
config.RESULTS_DIR = ROOT / "results/extra" / ("quick" if config.QUICK else "")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from mesgraph.experiment import run_experiment  # noqa: E402
from mesgraph.training import pos_weight, set_seed  # noqa: E402

IMAGE_CACHE = ROOT / "results/extra" / "cache"


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- mmist early fusion
# paper


# encoder per modality -> agregasi (mean atau cat) -> classifier, opsional
# reconstruction
class PaperEarlyFusion(nn.Module):

    def __init__(self, dims, agg="mean", reconstruct=False, hidden=32, dropout=0.5):
        super().__init__()
        self.agg, self.reconstruct = agg, reconstruct
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout))
            for d in dims
        )
        fused = hidden if agg == "mean" else hidden * len(dims)
        self.head = nn.Sequential(
            nn.Linear(fused, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        if reconstruct:
            self.decoders = nn.ModuleList(nn.Linear(fused, d) for d in dims)

    def forward(self, xs, avail):
        h = [
            enc(x) * avail[:, [k]] for k, (enc, x) in enumerate(zip(self.encoders, xs))
        ]
        if self.agg == "mean":
            fused = torch.stack(h).sum(0) / avail.sum(1, keepdim=True).clamp(min=1)
        else:
            fused = torch.cat(h, dim=1)
        return self.head(fused).squeeze(-1), fused


def paper_early_fusion(agg, reconstruct, rec_weight=0.1):
    def method(ctx):
        set_seed(ctx.seed)
        xs = [torch.tensor(ctx.ff.Z[m]) for m in ctx.ff.names]
        avail = torch.tensor(ctx.ff.A, dtype=torch.float32)
        y = torch.tensor(ctx.y, dtype=torch.float32)
        fit, val = torch.tensor(ctx.fit_idx), torch.tensor(ctx.val_idx)
        net = PaperEarlyFusion(ctx.ff.dims, agg, reconstruct)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight(ctx.y[ctx.fit_idx]))
        opt = torch.optim.Adam(
            net.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY
        )

        def total_loss(idx):
            logit, fused = net(xs, avail)
            loss = loss_fn(logit[idx], y[idx])
            if reconstruct:
                rec = 0.0
                for k, dec in enumerate(net.decoders):
                    m = avail[idx, k] > 0
                    if m.any():
                        rec = rec + ((dec(fused[idx][m]) - xs[k][idx][m]) ** 2).mean()
                loss = loss + rec_weight * rec
            return loss

        best, state, wait = np.inf, copy.deepcopy(net.state_dict()), 0
        for _ in range(config.EPOCHS):
            net.train()
            opt.zero_grad()
            total_loss(fit).backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                v = total_loss(val).item()
            if v < best - 1e-4:
                best, state, wait = v, copy.deepcopy(net.state_dict()), 0
            else:
                wait += 1
                if wait >= config.PATIENCE:
                    break
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            prob = torch.sigmoid(net(xs, avail)[0]).numpy()
        return {"prob": prob}

    return method


def mmist_methods(data):
    return {
        "p_early_mean": paper_early_fusion("mean", False),
        "p_early_cat": paper_early_fusion("cat", False),
        "p_early_mean_rec": paper_early_fusion("mean", True),
        "p_early_cat_rec": paper_early_fusion("cat", True),
    }


# ---------------------------------------------------------------- odir cnn paper

IMG = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# semua foto fundus -> uint8 (n, 2, 3, 224, 224), di-cache ke disk
def load_images(data):
    from PIL import Image

    tag = "quick" if config.QUICK else "full"
    path = IMAGE_CACHE / f"odir_{IMG}_{tag}.npy"
    names = data.notes["image_names"]
    n = 300 if config.QUICK else len(names)
    if path.exists():
        return np.load(path, mmap_mode="r")
    IMAGE_CACHE.mkdir(parents=True, exist_ok=True)
    root = config.DATA_DIR / "odir-5k" / "training-images"
    arr = np.zeros((len(names), 2, 3, IMG, IMG), dtype=np.uint8)
    stamp(f"decode {n * 2} foto fundus ke {IMG}x{IMG}")
    for i in range(n):
        for j in range(2):
            im = Image.open(root / names[i, j]).convert("RGB").resize((IMG, IMG))
            arr[i, j] = np.asarray(im).transpose(2, 0, 1)
    np.save(path, arr)
    return np.load(path, mmap_mode="r")


# resnet-50 bersama untuk kedua mata, fitur dijumlah (fusi sum), satu logit
class SumFusionCNN(nn.Module):

    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, 1))

    def forward(self, x):  # x: (b, 2, 3, H, W)
        b = x.shape[0]
        f = self.backbone(x.flatten(0, 1)).view(b, 2, -1).sum(1)
        return self.head(f).squeeze(-1)


def to_input(batch_u8, device, train):
    x = torch.from_numpy(np.ascontiguousarray(batch_u8)).to(device).float() / 255.0
    b = x.shape[0]
    x = (x.flatten(0, 1) - MEAN.to(device)) / STD.to(device)
    x = x.view(b, 2, 3, IMG, IMG)
    if train:
        flip = torch.rand(b, device=device) < 0.5
        x[flip] = x[flip].flip(-1)
    return x


def cnn_sum_fusion(images, epochs, lr=1e-4, batch=32):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    def predict(net, idx):
        net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(idx), 64):
                out.append(
                    torch.sigmoid(
                        net(to_input(images[idx[s : s + 64]], device, False))
                    ).cpu()
                )
        return torch.cat(out).numpy()

    def method(ctx):
        set_seed(ctx.seed)
        fit, val = ctx.fit_idx, ctx.val_idx
        if config.QUICK:
            fit, val = fit[fit < 300][:120], val[val < 300][:60]
        y = torch.tensor(ctx.y, dtype=torch.float32)
        net = SumFusionCNN().to(device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight(ctx.y[fit]).to(device))
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        rng = np.random.default_rng(ctx.seed)

        best, state = np.inf, copy.deepcopy(net.state_dict())
        for ep in range(epochs):
            net.train()
            order = rng.permutation(fit)
            for s in range(0, len(order), batch):
                idx = np.sort(order[s : s + batch])
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                logit = net(to_input(images[idx], device, True))
                loss_fn(logit, y[idx].to(device)).backward()
                opt.step()
            pv = predict(net, val)
            yv = ctx.y[val]
            v = float(
                nn.functional.binary_cross_entropy(
                    torch.tensor(pv).clamp(1e-6, 1 - 1e-6),
                    torch.tensor(yv, dtype=torch.float32),
                )
            )
            stamp(
                f"  seed={ctx.seed} fold={ctx.fold} "
                f"epoch={ep + 1}/{epochs} val_bce={v:.4f}"
            )
            if v < best:
                best, state = v, copy.deepcopy(net.state_dict())
        net.load_state_dict(state)

        test = ctx.test_idx
        if config.QUICK:
            test = test[test < 300][:60]
        prob = np.zeros(len(ctx.y), dtype=np.float32)
        prob[test] = predict(net, test)
        del net
        if device.type == "mps":
            torch.mps.empty_cache()
        return {"prob": prob, "eval_idx": test}

    return method


def odir_methods(data):
    epochs = 1 if config.QUICK else 5
    return {"p_cnn_resnet50_sum": cnn_sum_fusion(load_images(data), epochs)}


steps = [
    (
        "08_mmist_early_fusion",
        lambda: run_experiment(
            "08_mmist_early_fusion", mmist_methods, tasks=["mmist-ccrcc"]
        ),
    ),
    (
        "08_odir_cnn",
        lambda: run_experiment("08_odir_cnn", odir_methods, tasks=["odir-5k-binary"]),
    ),
]

if __name__ == "__main__":
    t0 = time.time()
    for name, fn in steps:
        stamp(f"START {name}")
        if name == "08_odir_cnn":
            config.SEEDS = [0]  # fine-tuning gambar: satu seed saja
        fn()
        stamp(f"DONE  {name} (total {(time.time() - t0) / 60:.1f} min)")
    stamp("ALL DONE")
