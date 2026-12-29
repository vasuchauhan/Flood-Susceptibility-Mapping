"""Rebuild Data/TWI.tif and Data/SPI.tif from the Copernicus 30 m elevation model.

    pip install -r requirements-data.txt
    python derive_terrain.py

With a = upstream area per metre of contour and b = slope angle:

    TWI = ln(a / tan b)      SPI = ln(a * tan b)

Water is routed over a wider area than the district, so that rivers enter it
carrying the flow from their whole catchment.
"""

import os

import numpy as np
import pyflwdir
import rasterio
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject

import final_code as fc

DEM_URL = (
    "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif"
)
DEM_NAME = "Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
BUFFER_DEG = 0.25
MIN_TAN_SLOPE = 0.001  # flat cells would otherwise divide by zero


def read_dem(bounds):
    """Return (elevation, transform) for lon/lat bounds."""
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    left, bottom, right, top = bounds
    tiles = [
        rasterio.open(DEM_URL.format(DEM_NAME.format(lat=lat, lon=lon)))
        for lat in range(int(np.floor(bottom)), int(np.ceil(top)))
        for lon in range(int(np.floor(left)), int(np.ceil(right)))
    ]
    dem, transform = merge(tiles, bounds=bounds)
    for tile in tiles:
        tile.close()
    return dem[0], transform


def route_flow(dem, transform):
    """Return (flow directions, upstream area in m2, tangent of slope)."""
    flow = pyflwdir.from_dem(dem, nodata=-9999, transform=transform, latlon=True)
    area = flow.upstream_area("m2")
    dx, dy = cell_size(dem.shape, transform)
    down, across = np.gradient(dem.astype("float64"))
    tan_slope = np.hypot(across / dx, down / dy)
    return flow, area, np.maximum(tan_slope, MIN_TAN_SLOPE)


def cell_size(shape, transform):
    """Return the (east-west, north-south) cell size in metres; the first varies by row."""
    lat = transform.f + (np.arange(shape[0]) + 0.5) * transform.e
    return (transform.a * 111320 * np.cos(np.radians(lat)))[:, None], -transform.e * 110900


def buffered_bounds():
    with rasterio.open(fc.DATA_DIR / fc.FACTORS["Elevation"].filename) as ref:
        b = ref.bounds
    return b.left - BUFFER_DEG, b.bottom - BUFFER_DEG, b.right + BUFFER_DEG, b.top + BUFFER_DEG


def main():
    dem, transform = read_dem(buffered_bounds())
    _, area, tan_slope = route_flow(dem, transform)
    dx, dy = cell_size(dem.shape, transform)
    specific_area = area / np.sqrt(dx * dy)

    with rasterio.open(fc.DATA_DIR / fc.FACTORS["Elevation"].filename) as ref:
        profile = {**ref.profile, "dtype": "float32", "nodata": -9999, "compress": "deflate", "predictor": 3}
        district = ref.read(1, masked=True).filled(0) > 0
        # The elevation raster has holes in the west that the LULC raster does not.
        lulc = np.zeros(ref.shape, "uint8")
        with rasterio.open(fc.DATA_DIR / fc.FACTORS["LULC"].filename) as src:
            reproject(rasterio.band(src, 1), lulc, dst_transform=ref.transform, dst_crs=ref.crs,
                      dst_nodata=0, resampling=Resampling.nearest)
        district |= lulc > 0

    for name, values in (
        ("TWI", np.log(specific_area / tan_slope)),
        ("SPI", np.log(specific_area * tan_slope)),
    ):
        out = np.full(district.shape, np.nan, "float32")
        reproject(values.astype("float32"), out, src_transform=transform, src_crs="EPSG:4326",
                  dst_transform=profile["transform"], dst_crs=profile["crs"],
                  dst_nodata=np.nan, resampling=Resampling.nearest)
        out = np.where(district & np.isfinite(out), out.round(2), -9999).astype("float32")
        with rasterio.open(fc.DATA_DIR / f"{name}.tif", "w", **profile) as dst:
            dst.write(out, 1)
        valid = out[out != -9999]
        print(f"{name}: {valid.min():.2f} to {valid.max():.2f}, {valid.size / district.sum():.1%} of the district")


if __name__ == "__main__":
    main()
