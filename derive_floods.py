"""Map riverbank flood damage since 2020 from Sentinel-2 and add it to the flood points.

    pip install -r requirements-data.txt
    python derive_floods.py

A patch counts as flood damage if it was vegetated one autumn, bare the next, lies
close to river level and is joined to the river channel. Only damage of that kind
is found: floods that left the vegetation standing, or that hit built-up ground,
are missed.
"""

import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform as transform_coords
from rasterio.windows import from_bounds
from scipy import ndimage

import derive_terrain as terrain
import final_code as fc

# Two cloud-free scenes per autumn. The west of the district is in tile 43SFR.
SCENES = {
    2020: ["S2B_{}_20201006_1_L2A", "S2B_{}_20201016_1_L2A"],
    2021: ["S2A_{}_20211016_2_L2A", "S2B_{}_20211031_1_L2A"],
    2022: ["S2B_{}_20221016_0_L2A", "S2A_{}_20221031_0_L2A"],
    2023: ["S2A_{}_20231006_0_L2A", "S2A_{}_20231105_0_L2A"],
    2024: ["S2B_{}_20241015_0_L2A", "S2B_{}_20241104_0_L2A"],
    2025: ["S2A_{}_20251017_0_L2A", "S2B_{}_20251109_{}_L2A"],
    2026: ["S2A_{}_20261022_0_L2A", "S2B_{}_20261104_0_L2A"],
}
SCENE_URL = (
    "/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/"
    "43/S/{square}/{year}/{month}/{scene}/{band}.tif"
)

# Working grid: UTM 43N, 20 m
LEFT, BOTTOM, RIGHT, TOP = 680800, 3511480, 770360, 3590420
TILE_SEAM = 700000
CELL = 20
CRS = "EPSG:32643"
TRANSFORM = from_origin(LEFT, TOP, CELL, CELL)
SHAPE = ((TOP - BOTTOM) // CELL, (RIGHT - LEFT) // CELL)

VEGETATED_NDVI = 0.4
BARE_NDVI = 0.2
SNOW_RED = 3000  # brighter than this in red is snow, not bare ground
DARK_NIR = 500  # darker than this in near infrared is shadow or a reservoir
MAX_ELEVATION_M = 3000  # above this, early snow and dying grass look like damage
STREAM_KM2 = 20  # upstream area at which a channel counts as a river
MAX_HEIGHT_M = 10  # above the river the cell drains to
MAX_DISTANCE_M = 300
MIN_CELLS = 10  # 0.4 ha
MIN_SPACING_M = 500  # between points of the same year

# Checked by eye against the images: building work beside the river, not a flood.
REJECTED = [(77.157993, 32.137623)]


def read_band(scene, square, band):
    name = scene.format(f"43S{square}", 1 if square == "FR" else 0)
    date = name.split("_")[2]
    left, right = (LEFT, TILE_SEAM) if square == "FR" else (TILE_SEAM, RIGHT)
    url = SCENE_URL.format(square=square, year=date[:4], month=int(date[4:6]), scene=name, band=band)
    with rasterio.open(url) as src:
        return src.read(
            1,
            window=from_bounds(left, BOTTOM, right, TOP, src.transform),
            out_shape=(SHAPE[0], (right - left) // CELL),
            resampling=Resampling.average,
        ).astype("float32")


def read_autumn(year):
    """Return (NDVI, red, near infrared) for a year.

    NDVI is the greener of the two scenes and red the darker, which removes passing
    cloud and snow. Near infrared is the darker, so that shadow in either shows up.
    """

    def read(args):
        scene, band = args
        return np.hstack([read_band(scene, square, band) for square in ("FR", "GR")])

    jobs = [(scene, band) for scene in SCENES[year] for band in ("B04", "B08")]
    with ThreadPoolExecutor(4) as pool:
        red_a, nir_a, red_b, nir_b = pool.map(read, jobs)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.fmax((nir_a - red_a) / (nir_a + red_a), (nir_b - red_b) / (nir_b + red_b))
    return ndvi, np.minimum(red_a, red_b), np.minimum(nir_a, nir_b)


def to_grid(source, src_transform, src_crs, resampling, src_nodata=None):
    out = np.full(SHAPE, np.nan, "float32")
    reproject(source.astype("float32"), out, src_transform=src_transform, src_crs=src_crs,
              src_nodata=src_nodata, dst_transform=TRANSFORM, dst_crs=CRS,
              dst_nodata=np.nan, resampling=resampling)
    return out


def river_zone():
    """Return (cells near river level and inside the district, river cells)."""
    dem, transform = terrain.read_dem(terrain.buffered_bounds())
    flow, area, _ = terrain.route_flow(dem, transform)
    km2 = area / 1e6
    height = flow.hand(km2 >= STREAM_KM2, dem)
    elevation = to_grid(dem, transform, "EPSG:4326", Resampling.bilinear)
    height = to_grid(height, transform, "EPSG:4326", Resampling.bilinear)
    rivers = to_grid(km2, transform, "EPSG:4326", Resampling.max) >= STREAM_KM2
    with rasterio.open(fc.DATA_DIR / fc.FACTORS["LULC"].filename) as src:
        district = np.isfinite(
            to_grid(src.read(1), src.transform, src.crs, Resampling.nearest, src.nodata)
        )
    near = ndimage.distance_transform_edt(~rivers) * CELL <= MAX_DISTANCE_M
    zone = district & near & (height <= MAX_HEIGHT_M) & (elevation <= MAX_ELEVATION_M)
    return zone, rivers


def flood_patches(before, after, red, nir, zone, rivers):
    """Label patches that lost their vegetation and are joined to the river channel."""
    eight = np.ones((3, 3))
    bare = (after <= BARE_NDVI) & (red < SNOW_RED) & (nir > DARK_NIR) & zone
    joined, _ = ndimage.label(bare, eight)
    channel = np.isin(joined, np.setdiff1d(joined[rivers], 0))
    labels, _ = ndimage.label(channel & (before >= VEGETATED_NDVI), eight)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels, sizes


def patch_points(labels, sizes):
    """Return the innermost cell of each patch, largest first, keeping them apart."""
    points = []
    boxes = ndimage.find_objects(labels)
    for label in np.argsort(-sizes, kind="stable"):
        if sizes[label] < MIN_CELLS:
            break
        box = boxes[label - 1]
        depth = ndimage.distance_transform_edt(np.pad(labels[box] == label, 1))[1:-1, 1:-1]
        row, col = np.unravel_index(depth.argmax(), depth.shape)
        row, col = row + box[0].start, col + box[1].start
        if all(np.hypot(row - r, col - c) * CELL >= MIN_SPACING_M for r, c in points):
            points.append((row, col))
    return points


def main():
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    with ThreadPoolExecutor(3) as pool:
        zone_job = pool.submit(river_zone)
        autumns = dict(zip(SCENES, pool.map(read_autumn, SCENES)))
        zone, rivers = zone_job.result()
    rows = []
    for year in range(2021, 2027):
        before = autumns[year - 1][0]
        labels, sizes = flood_patches(before, *autumns[year], zone, rivers)
        points = patch_points(labels, sizes)
        area = sizes[sizes >= MIN_CELLS].sum() * CELL**2 / 1e4
        print(f"{year}: {(sizes >= MIN_CELLS).sum()} patches, {area:.1f} ha, {len(points)} points")
        if not points:
            continue
        lons, lats = transform_coords(
            CRS,
            "EPSG:4326",
            [LEFT + (col + 0.5) * CELL for _, col in points],
            [TOP - (row + 0.5) * CELL for row, _ in points],
        )
        kept = [p for p in zip(lons, lats) if not any(np.allclose(p, r, atol=1e-4, rtol=0) for r in REJECTED)]
        for number, (lon, lat) in enumerate(kept, 1):
            rows.append([f"S2-{year}-{number:02d}", year, f"{lon:.6f}", f"{lat:.6f}", 1, "Sentinel-2"])

    with open(fc.FLOOD_POINTS, newline="") as file:
        header, *existing = csv.reader(file)
    kept = [row for row in existing if row[-1] != "Sentinel-2"]
    with open(fc.FLOOD_POINTS, "w", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows([header, *kept, *rows])
    print(f"{fc.FLOOD_POINTS.name}: kept {len(kept)} points, wrote {len(rows)}")


if __name__ == "__main__":
    main()
