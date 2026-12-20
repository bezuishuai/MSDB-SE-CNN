"""Crop paired wheat patches from georeferenced UAV orthomosaics.

Install with python -m pip install numpy scipy rasterio pyproj
Set the paths below for one acquisition, then run python preprocess.py.
For another acquisition, use a new output directory and unique sample IDs.
The released samples are already processed. Full mosaics and RTK positions
are omitted. This version uses the grid of each source raster to define
a common 1 m footprint. Earlier fixed-pixel crops can differ.

Each TIFF contains a color view on page 1 and all float32 bands on page 2.
The RGB view shows true color. The MS view maps NIR, Red and Green to
display red, green and blue. RedEdge is retained in the four-band data.
Read the second page for quantitative analysis. Avoid resaving the files
in a photo editor because it may discard the data page.
"""
import csv
import re
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Geod, Transformer
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.ndimage import map_coordinates


# ================= INPUT PATHS FOR ONE ACQUISITION =================
# Use absolute paths or paths relative to this script.
RGB_TIF = r""       # RGB orthomosaic, bands 1-3 = Red, Green, Blue
POINTS_CSV = r""    # id,longitude,latitude,chlorophyll (optional plot_id)

# Choose ONE multispectral input. Use calibrated reflectance.
MS_TIF = r""        # Four bands in order Green, Red, RedEdge, NIR
# Or leave MS_TIF empty and supply all four single-band orthomosaics.
GREEN_TIF = r""
RED_TIF = r""
REDEDGE_TIF = r""
NIR_TIF = r""

# ================= OUTPUT AND RADIOMETRIC SETTINGS =================
OUTPUT_DIR = r"patches"   # New directory for rgb/, ms/ and labels.csv
ID_PREFIX = ""            # Optional acquisition ID for numeric point IDs
KEEP_GEOLOCATION = False  # True embeds RTK locations in the output TIFFs
RGB_DIVISOR = 255.0       # For 8-bit RGB. Adjust to match other encodings.
MS_DIVISOR = None         # Use TIFF scale/offset, or set the product divisor
MAX_INVALID = 0.10        # Stop when over 10% of a patch has no data

ROOT = Path(__file__).resolve().parent
SIZE = 128
SIDE_M = 1.0
RGB = ("Red", "Green", "Blue")
MS = ("Green", "Red", "RedEdge", "NIR")
GEOD = Geod(ellps="WGS84")


def read_points(path):
    """WGS84 decimal degrees and measured chlorophyll in micrograms per gram."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "longitude", "latitude", "chlorophyll"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("POINTS_CSV needs id,longitude,latitude,chlorophyll")
        points, ids = [], set()
        for row in reader:
            sid = row["id"].strip()
            if ID_PREFIX:
                sid = f"{ID_PREFIX}_{sid.zfill(3) if sid.isdigit() else sid}"
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sid) or sid.lower() in ids:
                raise ValueError(f"Invalid or duplicate sample ID: {sid}")
            ids.add(sid.lower())
            x, y = float(row["longitude"]), float(row["latitude"])
            if not (-180 < x < 180 and -90 < y < 90):
                raise ValueError(f"{sid}: check WGS84 coordinates")
            value = float(row["chlorophyll"])
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{sid}: invalid chlorophyll measurement")
            item = dict(id=sid, chlorophyll=value, rgb=f"rgb/{sid}.tif", ms=f"ms/{sid}.tif")
            if "plot_id" in row:
                item["plot_id"] = row["plot_id"].strip()
                if not item["plot_id"]:
                    raise ValueError(f"{sid}: missing plot_id")
            points.append((x, y, item))
    if not points:
        raise ValueError("No rows in POINTS_CSV")
    return points


def target_grid(x, y):
    """Define the same 1 m square at the RTK point for both sensor grids."""
    delta = 1e-5
    mx = GEOD.inv(x - delta, y, x + delta, y)[2] / (2 * delta)
    my = GEOD.inv(x, y - delta, x, y + delta)[2] / (2 * delta)
    step = SIDE_M / SIZE
    offsets = (np.arange(SIZE, dtype=np.float64) + 0.5 - SIZE / 2) * step
    xx, yy = np.meshgrid(x + offsets / mx, y - offsets / my)
    if KEEP_GEOLOCATION:
        transform = from_origin(x - SIDE_M / (2*mx), y + SIDE_M / (2*my), step/mx, step/my)
        return xx, yy, transform, "EPSG:4326"
    # In each published pair, the sampling point is the local origin in metres.
    transform = from_origin(-SIDE_M/2, SIDE_M/2, step, step)
    return xx, yy, transform, None


def crop_and_resample(s, xx, yy, bands, divisor):
    """Read only the contributing native pixels and a bilinear interpolation halo."""
    to_source = Transformer.from_crs(4326, s.crs, always_xy=True)
    xx, yy = to_source.transform(xx, yy, errcheck=True)
    # Inverse affine coordinates refer to pixel corners. Array indices refer to centers.
    col, row = ~s.transform * (xx, yy)
    col, row = col - 0.5, row - 0.5
    left, top = max(0, int(np.floor(col.min()))), max(0, int(np.floor(row.min())))
    right = min(s.width, int(np.floor(col.max())) + 2)
    bottom = min(s.height, int(np.floor(row.max())) + 2)
    if right <= left or bottom <= top:
        raise ValueError(f"Point outside {Path(s.name).name}")
    win = Window(left, top, right-left, bottom-top)
    if s.count == 4 and s.colorinterp[-1] == ColorInterp.alpha and len(bands) == 3:
        # Some RGBA mosaics also declare zero as nodata. A zero in only
        # one color channel is valid when the alpha mask is opaque.
        native = s.read(bands, window=win, out_dtype="float32")
        opaque = s.read(4, window=win) > 0
        native = np.ma.array(native, mask=np.broadcast_to(~opaque, native.shape))
    else:
        native = s.read(bands, window=win, masked=True, out_dtype="float32")
    coords = np.stack([row - top, col - left])
    inside = ((col >= -0.5) & (col < s.width - 0.5) &
              (row >= -0.5) & (row < s.height - 0.5))
    outputs, valid_masks = [], []
    for k, image in zip(bands, native):
        raw = image.filled(np.nan)
        valid = np.isfinite(raw)
        if divisor is None:
            if np.issubdtype(np.dtype(s.dtypes[k-1]), np.integer) and s.scales[k-1] == 1:
                raise ValueError("Integer MS: set MS_DIVISOR from the reflectance product.")
            v = raw * s.scales[k-1] + s.offsets[k-1]
        else:
            if not np.isfinite(divisor) or divisor <= 0:
                raise ValueError("Band divisors must be positive")
            v = raw / divisor
        if np.any(valid) and np.nanmedian(v[valid]) > 2:
            raise ValueError(f"Check the radiometric scale of {Path(s.name).name}")
        # Ignore masked neighbors and renormalize the remaining bilinear weights.
        numerator = np.where(valid, np.clip(v, 0, 1), 0).astype(np.float32)
        # order=1 is bilinear. Mode controls only the edge padding.
        weights = map_coordinates(valid.astype(np.float32), coords, order=1, mode="nearest")
        out = map_coordinates(numerator, coords, order=1, mode="nearest")
        good = inside & (weights > 1e-6)
        np.divide(out, weights, where=good, out=out)
        out[~good] = 0
        outputs.append(out)
        valid_masks.append(good)
    return outputs, valid_masks


def write_patch(path, values, names, affine, crs, mask):
    """Store a color view and the unaltered model input in one two-page TIFF."""
    data = np.stack(values).astype(np.float32, copy=False)
    grid = dict(driver="GTiff", width=SIZE, height=SIZE, crs=crs, transform=affine)
    if names == RGB:
        view = data
        description = "RGB true color"
    else:
        # Fixed reflectance limits for consistent display across acquisitions.
        limits = np.array([0.85, 0.16, 0.16], dtype=np.float32)[:, None, None]
        view = data[[3, 1, 0]] / limits
        description = "MS false color (NIR, Red, Green)"
    display = np.rint(255 * np.clip(view, 0, 1)).astype(np.uint8)

    # Page 1 uses standard 8-bit RGB for file managers and photo viewers.
    with rasterio.open(path, "w", **grid, count=3, dtype="uint8",
                       photometric="RGB", interleave="pixel") as dst:
        dst.write(display)
        dst.update_tags(PAGE_ROLE="display", TIFFTAG_IMAGEDESCRIPTION=(
            f"{description}. For analysis use page 2 ({', '.join(names)}, float32)."))

    # Page 2 retains the original band order and precision for training.
    # Encode any uncovered pixels on this page only. Valid zeros are retained.
    nodata = None
    if not mask.all():
        nodata = np.nan
        data[:, ~mask] = nodata
    with rasterio.open(path, "w", **grid, count=len(names), dtype="float32",
                       APPEND_SUBDATASET="YES", compress="deflate", predictor=3,
                       interleave="band", nodata=nodata) as dst:
        dst.write(data)
        dst.descriptions = names
        dst.update_tags(PAGE_ROLE="model_input")
        if names == RGB:
            dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
        else:
            dst.colorinterp = (ColorInterp.undefined,) * len(names)


def main():
    singles = (GREEN_TIF, RED_TIF, REDEDGE_TIF, NIR_TIF)
    if not RGB_TIF or not POINTS_CSV:
        raise SystemExit("Fill in RGB_TIF and POINTS_CSV at the top of preprocess.py.")
    if (MS_TIF and any(singles)) or (not MS_TIF and not all(singles)):
        raise SystemExit("Provide either MS_TIF or all four single-band TIFF paths.")
    points = read_points(ROOT / POINTS_CSV)
    output = ROOT / OUTPUT_DIR
    if output.exists():
        raise SystemExit("Choose a new OUTPUT_DIR to keep previous patches intact.")

    with ExitStack() as stack:
        def open_raster(path, counts):
            src = stack.enter_context(rasterio.open(ROOT / path))
            if not src.crs or src.transform == rasterio.Affine.identity():
                raise ValueError(f"Check georeferencing of {path}")
            if src.count not in counts:
                raise ValueError(f"Expected band count {counts} in {path}")
            return src

        rgb = open_raster(RGB_TIF, (3, 4))
        if MS_TIF:
            reflectance = [(open_raster(MS_TIF, (4,)), [1, 2, 3, 4])]
        else:
            reflectance = [(open_raster(path, (1,)), [1]) for path in singles]

        output.mkdir(parents=True)
        for subdir in ("rgb", "ms"):
            (output / subdir).mkdir()
        for x, y, item in points:
            xx, yy, transform, crs = target_grid(x, y)
            rgb_data, masks = crop_and_resample(rgb, xx, yy, [1, 2, 3], RGB_DIVISOR)
            ms_data = []
            for src, bands in reflectance:
                values, valid = crop_and_resample(src, xx, yy, bands, MS_DIVISOR)
                ms_data.extend(values)
                masks.extend(valid)
            # This checks source coverage. Soil and other valid background remain.
            valid = np.logical_and.reduce(masks)
            missing = 1.0 - float(valid.mean())
            if missing > MAX_INVALID:
                raise ValueError(f"{item['id']}: {missing:.1%} missing. Check mosaic coverage.")
            for channel in rgb_data + ms_data:
                channel[~valid] = 0
            write_patch(output / item["rgb"], rgb_data, RGB, transform, crs, valid)
            write_patch(output / item["ms"], ms_data, MS, transform, crs, valid)

    with (output / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0][2]))
        writer.writeheader()
        writer.writerows(item for _, _, item in points)
    print(f"Wrote {len(points)} paired 128 x 128 patches and labels.csv to {output}")


if __name__ == "__main__":
    main()
