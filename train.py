"""Train MSDB-SE-CNN using two user-supplied tables of RGB and MS pairs.

Install with python -m pip install torch numpy rasterio scikit-learn matplotlib
Use Python 3.13 and PyTorch 2.9.1 to match the tested training environment.
Fill in TRAIN_CSV and VAL_CSV below, then run python train.py.

Each TIFF has two pages. Page 1 shows an 8-bit RGB or false-color composite.
The model reads page 2 only, with the original 3 or 4 float32 bands.
To inspect a data page, open rasterio.open("GTIFF_DIR:2:" + str(path)).
For MS the band order is Green, Red, RedEdge, NIR.

Each CSV needs id,chlorophyll,rgb,ms. Use the format in samples/labels.csv.
Chlorophyll is measured in micrograms per gram. TIFF paths are relative to
their CSV. To use the ten examples, make two disjoint lists of rows with
the same header in the samples directory. Choose the membership yourself.
For repeated observations, keep each plot in one set and include plot_id
in both files. The examples illustrate the input format and workflow.
Reproducing the study metrics requires the full dataset and study settings.
"""
import csv
import json
import random
from pathlib import Path

import numpy as np
import rasterio
import torch
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

# ====================== DATA INPUTS ======================
# Paths may be absolute or relative to this script.
TRAIN_CSV = r""    # Training table, e.g. samples/train.csv
VAL_CSV = r""      # Validation table, e.g. samples/val.csv
OUTPUT_DIR = r"runs/run_01"   # Choose a new directory for each run
# =========================================================

ROOT = Path(__file__).resolve().parent
BATCH_SIZE = 16
EPOCHS = 150
PATIENCE = 30
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 5e-4
SEED = 42
EPS = 1e-6
RGB = ("Red", "Green", "Blue")
MS = ("Green", "Red", "RedEdge", "NIR")


def open_data_page(path):
    """Select the float32 page, or accept an earlier single-page float32 patch."""
    path = Path(path).resolve()
    with rasterio.open(path) as first:
        has_view = first.tags().get("PAGE_ROLE") == "display"
        if not has_view and first.dtypes[0] != "float32":
            raise ValueError(f"{path}: supply an original model TIFF with float32 data")
    return rasterio.open("GTIFF_DIR:2:" + str(path) if has_view else str(path))


def load_pair(folder, row):
    """Return two HWC arrays. No pixel-level channel fusion."""
    with open_data_page(folder / row["rgb"]) as a, open_data_page(folder / row["ms"]) as b:
        if a.crs != b.crs or a.transform != b.transform:
            raise ValueError(f"{row['id']}: RGB and MS grids do not match")
        pair = []
        for src, expected in ((a, RGB), (b, MS)):
            if src.dtypes != ("float32",) * len(expected):
                raise ValueError(f"{src.name}: missing full-precision model input")
            if src.shape != (128, 128) or src.descriptions != expected:
                raise ValueError(f"{src.name}: expected 128 x 128 and bands {expected}")
            x = src.read(out_dtype="float32", masked=True).filled(0)
            if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
                raise ValueError(f"{src.name}: expected finite values in [0,1]")
            pair.append(np.ascontiguousarray(x.transpose(1, 2, 0)))
    return tuple(pair)


def load_data(train_csv, val_csv):
    """Read the two sets exactly as provided. Check for overlapping samples."""
    ids, groups, paths = set(), {}, set()
    parts = []
    groups_available = None
    for part, table in (("train", train_csv), ("val", val_csv)):
        samples = []
        with table.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
            if not {"id", "chlorophyll", "rgb", "ms"}.issubset(fields):
                raise ValueError(f"{table} needs id,chlorophyll,rgb,ms")
            has_groups = "plot_id" in fields
            if groups_available is not None and has_groups != groups_available:
                raise ValueError("Include plot_id in both tables or omit it from both.")
            groups_available = has_groups
            for row in reader:
                sid = row["id"].strip()
                if not sid or sid in ids:
                    raise ValueError(f"Missing or repeated sample ID: {sid}")
                ids.add(sid)
                if has_groups:
                    group = row["plot_id"].strip()
                    if not group or groups.setdefault(group, part) != part:
                        raise ValueError(f"{sid}: missing plot_id or plot shared across sets")
                for key in ("rgb", "ms"):
                    row[key] = row[key].strip()
                    path = (table.parent / row[key]).resolve()
                    if path in paths or path.stem != sid:
                        raise ValueError(f"{sid}: duplicate or mismatched {key} path")
                    paths.add(path)
                value = float(row["chlorophyll"])
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{sid}: expected positive chlorophyll in micrograms per gram")
                rgb, ms = load_pair(table.parent, row)
                samples.append((sid, rgb, ms, value))
        if len({s[3] for s in samples}) < 2:
            raise ValueError(f"{part}: need at least two distinct measurements for scaling and R2")
        parts.append(samples)
    return parts[0], parts[1]


def training_stats(train):
    stats = {}
    for name, idx in (("rgb", 1), ("ms", 2)):
        imgs = np.stack([s[idx] for s in train])
        stats[name + "_mean"] = imgs.mean(axis=(0, 1, 2)).tolist()
        stats[name + "_std"] = imgs.std(axis=(0, 1, 2)).tolist()
    y = np.asarray([s[3] for s in train], dtype=np.float64)
    stats["target_mean"] = float(y.mean())
    stats["target_std"] = float(y.std(ddof=1))
    return stats


def augment(rgb, ms):
    # Share both flips and the rotation. Draw one independent gain per band.
    if np.random.rand() > 0.5:
        rgb, ms = np.flip(rgb, 0), np.flip(ms, 0)
    if np.random.rand() > 0.5:
        rgb, ms = np.flip(rgb, 1), np.flip(ms, 1)
    k = np.random.choice([0, 1, 2, 3])
    rgb, ms = np.rot90(rgb, k), np.rot90(ms, k)
    if np.random.rand() > 0.4:
        gains = np.random.uniform(0.98, 1.02, size=7)
        rgb, ms = rgb * gains[:3], ms * gains[3:]
    return rgb.copy(), ms.copy()


class WheatDataset(Dataset):
    def __init__(self, samples, stats, training=False):
        self.samples = samples
        self.stats = stats
        self.training = training
        self.norm = {k: torch.tensor(stats[k], dtype=torch.float32).view(-1, 1, 1)
                     for k in ("rgb_mean", "rgb_std", "ms_mean", "ms_std")}

    def __len__(self):
        return len(self.samples)

    def normalize(self, image, name):
        t = torch.from_numpy(image).permute(2, 0, 1).float()
        return (t - self.norm[name + "_mean"]) / (self.norm[name + "_std"] + EPS)

    def __getitem__(self, idx):
        _, rgb, ms, value = self.samples[idx]
        if self.training:
            rgb, ms = augment(rgb, ms)
        target = (value - self.stats["target_mean"]) / (self.stats["target_std"] + EPS)
        return (self.normalize(rgb, "rgb"), self.normalize(ms, "ms"),
                torch.tensor([target], dtype=torch.float32))


class SE(nn.Module):
    def __init__(self, channels=448, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(nn.Linear(channels, hidden, bias=False), nn.ReLU(),
                                nn.Linear(hidden, channels, bias=False), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


def branch(n_in):
    layers = []
    for i, n_out in enumerate((16, 32, 64, 128)):
        block = [nn.Conv2d(n_in, n_out, 3, stride=1, padding=1),
                 nn.BatchNorm2d(n_out), nn.ReLU()]
        if i:
            block.append(nn.MaxPool2d(2))
        layers.append(nn.Sequential(*block))
        n_in = n_out
    return nn.Sequential(*layers)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = branch(3)
        self.ms = branch(4)

    @staticmethod
    def levels(layers, x):
        stem = layers[0](x)
        l1 = layers[1](stem)
        l2 = layers[2](l1)
        l3 = layers[3](l2)
        return l1, l2, l3

    def forward(self, rgb, ms):
        return self.levels(self.rgb, rgb) + self.levels(self.ms, ms)


class MSDBSECNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.se = SE()
        self.head = nn.Sequential(nn.Linear(448, 128), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(128, 1))
        nn.init.normal_(self.head[-1].weight, std=0.001)

    def forward(self, rgb, ms):
        levels = self.backbone(rgb, ms)
        features = torch.cat([self.gap(x).flatten(1) for x in levels], dim=1)
        return self.head(self.se(features))


@torch.no_grad()
def evaluate(model, samples, stats, device):
    model.eval()
    preds = []
    loader = DataLoader(WheatDataset(samples, stats), batch_size=BATCH_SIZE, shuffle=False)
    for rgb, ms, _ in loader:
        raw = model(rgb.to(device), ms.to(device)).cpu().numpy().ravel()
        preds.append(raw * np.float64(stats["target_std"]) + np.float64(stats["target_mean"]))
    pred = np.concatenate(preds)
    true = np.asarray([s[3] for s in samples], dtype=np.float64)
    metrics = dict(r2=float(r2_score(true, pred)),
                   rmse_ug_g=float(np.sqrt(mean_squared_error(true, pred))),
                   mape_percent=float(100 * mean_absolute_percentage_error(true, pred)))
    return metrics, pred


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plot_scatter(path, split, samples, predictions, metrics):
    """Save the selected checkpoint's measured-versus-predicted plot."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    measured = np.asarray([item[3] for item in samples])
    lo = min(measured.min(), predictions.min())
    hi = max(measured.max(), predictions.max())
    fig = Figure(figsize=(6, 6), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.scatter(measured, predictions, s=28, c="black", alpha=0.65, edgecolors="none")
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5)
    pad = (hi - lo) * 0.04
    ax.set(xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad), aspect="equal",
           xlabel="Measured leaf chlorophyll (µg/g)", ylabel="Predicted leaf chlorophyll (µg/g)")
    ax.set_title(f"{split} (n = {len(samples)})\n"
                 f"R² = {metrics['r2']:.4f}    RMSE = {metrics['rmse_ug_g']:.2f} µg/g    "
                 f"MAPE = {metrics['mape_percent']:.2f}%", fontsize=11)
    fig.savefig(path, dpi=150)


def train(train_csv, val_csv, output, seed=SEED, epochs=EPOCHS, device="auto"):
    if not 1 <= epochs <= EPOCHS:
        raise ValueError("epochs must be between 1 and 150")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, val = load_data(train_csv, val_csv)
    stats = training_stats(tr)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "normalization.json", stats)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader = DataLoader(WheatDataset(tr, stats, training=True),
                        batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    model = MSDBSECNN().to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    settings = dict(seed=seed, epochs=epochs, device=device, batch_size=BATCH_SIZE,
                    optimizer="Adam", lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                    cosine_t_max=EPOCHS, patience=PATIENCE, loss="MSE", params=params,
                    torch_version=str(torch.__version__), numpy_version=np.__version__,
                    train_ids=[s[0] for s in tr], val_ids=[s[0] for s in val])
    save_json(output / "settings.json", settings)
    print(f"Train {len(tr)} | Validation {len(val)} | {params:,} parameters | {device}")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = nn.MSELoss()
    best, wait, best_epoch = -np.inf, 0, 0
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "lr", "train_batch_mse", "val_r2", "val_rmse_ug_g", "val_mape_percent"])
        for epoch in range(1, epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            model.train()
            total = 0.0
            for rgb, ms, y in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(rgb.to(device), ms.to(device)), y.to(device))
                loss.backward()
                optimizer.step()
                total += loss.item()
            scheduler.step()
            metrics, _ = evaluate(model, val, stats, device)
            log.writerow([epoch, lr, total / len(loader), *metrics.values()])
            f.flush()
            if metrics["r2"] > best:
                best, wait, best_epoch = metrics["r2"], 0, epoch
                torch.save(model.state_dict(), output / "model_best.pth")
            else:
                wait += 1
            if not wait or epoch % 20 == 0:
                print(f"Epoch {epoch:3d} | val R2 {metrics['r2']:.5f} | best epoch {best_epoch}")
            if wait >= PATIENCE:
                break

    model.load_state_dict(torch.load(output / "model_best.pth", map_location=device, weights_only=True))
    report = {"best_epoch": best_epoch, "epochs_run": epoch}
    for key, samples in (("train", tr), ("val", val)):
        report[key], predictions = evaluate(model, samples, stats, device)
        with (output / f"{key}_predictions.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "measured_ug_g", "predicted_ug_g"])
            writer.writerows((s[0], s[3], pred) for s, pred in zip(samples, predictions))
        plot_scatter(output / f"{key}_scatter.png", "Training" if key == "train" else "Validation",
                     samples, predictions, report[key])
    save_json(output / "metrics.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if not TRAIN_CSV or not VAL_CSV:
        raise SystemExit("Set TRAIN_CSV and VAL_CSV at the top of train.py before training.")
    if (ROOT / OUTPUT_DIR).exists():
        raise SystemExit("Choose a new OUTPUT_DIR for this run.")
    train(ROOT / TRAIN_CSV, ROOT / VAL_CSV, ROOT / OUTPUT_DIR)
