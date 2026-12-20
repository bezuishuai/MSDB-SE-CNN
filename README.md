# MSDB-SE-CNN for winter wheat leaf chlorophyll estimation

This repository provides a dual-branch regression model, a script for extracting paired image patches from UAV orthomosaics, and **10 paired RGB and multispectral samples** with measured leaf chlorophyll content in **µg/g**. The examples were acquired with a DJI M3M on 22 January, 3 March and 10 March 2026.

Each row in [samples/labels.csv](samples/labels.csv) links one sampling point to its measurement (`chlorophyll`) and two TIFF paths (`rgb` and `ms`). Paths are relative to the CSV file. The two images with the same `id` cover the same 1 m × 1 m area. Each pair uses a local coordinate system centered on its sampling point. Absolute field coordinates are omitted.

## Read the data

**Use page 2 of each TIFF for analysis and training.** Most photo viewers show page 1. Resaving a file in a photo editor may discard page 2.

| TIFF | Page 1 · 8-bit display | Page 2 · float32 model input |
|---|---|---|
| `samples/rgb/` | True color | Red, Green, Blue |
| `samples/ms/` | False color with NIR, Red and Green mapped to display red, green and blue | Green, Red, RedEdge, NIR |

All pages are 128 × 128 pixels. The false-color view uses fixed upper display limits of 0.85, 0.16 and 0.16, respectively. This stretch applies only to the preview. The second page retains the four resampled spectral bands, including red edge.

## Check an example

The scripts were tested with Python 3.13.5 and PyTorch 2.9.1 on Windows. In a fresh Python environment, run the following command from the repository root.

```sh
python -m pip install -r requirements.txt
```

Run this Python snippet from the same directory to check the first pair without assigning any samples to training or validation.

```python
import csv
from pathlib import Path
from train import load_pair

folder = Path("samples")
with (folder / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
    row = next(csv.DictReader(f))
rgb, ms = load_pair(folder, row)
print(row["id"], row["chlorophyll"], rgb.shape, ms.shape)
```

Expected output

```text
260122_M3M_002 1192.710539 (128, 128, 3) (128, 128, 4)
```

## Train the model

1. Choose disjoint training and validation observations. Save the selected rows of `samples/labels.csv` as `samples/train.csv` and `samples/val.csv`, keeping the header in each. Each set needs at least two distinct target values. For repeated observations of a plot, keep that plot in a single set and include the same `plot_id` field in both tables to enable the overlap check.
2. Set the input paths near the top of [train.py](train.py). Choose a new output directory for each run.

   ```python
   TRAIN_CSV = r"samples/train.csv"
   VAL_CSV = r"samples/val.csv"
   OUTPUT_DIR = r"runs/run_01"
   ```

3. Run `python train.py`. The script trains the full MSDB-SE-CNN once. It uses training statistics for normalization, applies augmentation only during training and selects the checkpoint with the highest internal validation R².

The default run uses seed 42, batch size 16, Adam with learning rate 0.0002 and weight decay 0.0005, mean squared error, cosine annealing over 150 epochs and early stopping after 30 epochs without improvement. The output directory contains the selected weights, normalization statistics, settings, learning history, training and validation predictions, scatter plots and metrics. RMSE is expressed in µg/g and MAPE in percent.

## Process your own orthomosaics

The ten examples are already processed. To create new pairs, edit [preprocess.py](preprocess.py) for one acquisition at a time, then run `python preprocess.py`.

| Setting | Input |
|---|---|
| `RGB_TIF` | A georeferenced RGB orthomosaic. The default divisor of 255 assumes 8-bit RGB. |
| `MS_TIF` | A calibrated four-band orthomosaic ordered Green, Red, RedEdge, NIR. Alternatively, leave this blank and set `GREEN_TIF`, `RED_TIF`, `REDEDGE_TIF` and `NIR_TIF`. |
| `POINTS_CSV` | A UTF-8 table with columns `id,longitude,latitude,chlorophyll` and optional `plot_id`. Use WGS84 decimal degrees and measured chlorophyll in µg/g. |
| `OUTPUT_DIR` | A new directory for the paired TIFFs and `labels.csv`. Use unique sample IDs across acquisitions. |

Use spatially registered products. Radiometric calibration precedes cropping. The script applies the multispectral TIFF scale and offset unless an explicit `MS_DIVISOR` is given. Values are clipped to [0, 1]. The script maps a common 1 m square centered on the RTK point to each raster using its coordinate system and pixel transform, then samples all bands by bilinear interpolation. Valid soil background is retained.

## Scope of the release

The ten pairs support inspection of the image inputs, labels and training workflow. The full dataset, original train/validation assignments, orthomosaics, RTK coordinates, trained weights, ablation runs and external validation data are outside this release. Metrics from a user-selected split of these examples cannot reproduce the paper's performance estimates.

The archived training inputs used fixed source windows of 149 × 149 RGB pixels and 86 × 86 multispectral pixels, followed by bilinear resizing. The released preprocessing script and examples use a ground area defined from each raster's actual resolution. These procedures can yield different pixel values.
