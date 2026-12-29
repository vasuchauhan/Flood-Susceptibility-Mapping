import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import final_code as fc

SIZE = 100
TRANSFORM = from_origin(77.0, 32.5, 0.006, 0.006)  # 0.6 degrees, so 6 x 6 blocks
NAMES = list(fc.FACTORS)


@pytest.fixture
def data_dir(tmp_path):
    """Ten small rasters, with LULC in UTM like the real one."""
    rng = np.random.default_rng(0)
    for name, factor in fc.FACTORS.items():
        crs, transform, nodata = "EPSG:4326", TRANSFORM, 127
        if factor.prone_end:
            data, nodata = rng.normal(size=(SIZE, SIZE)).astype("float32"), -3.4028230607370965e38
        else:
            data = rng.integers(1, 6, (SIZE, SIZE)).astype("uint8")
        if name == "LULC":
            data = np.repeat(np.arange(SIZE) // 20 + 1, SIZE).reshape(SIZE, SIZE).astype("uint8")
            crs = "EPSG:32643"
            bounds = rasterio.transform.array_bounds(SIZE, SIZE, TRANSFORM)
            transform, w, h = calculate_default_transform("EPSG:4326", crs, SIZE, SIZE, *bounds)
            warped = np.full((h, w), nodata, "uint8")
            reproject(data, warped, src_transform=TRANSFORM, src_crs="EPSG:4326", dst_transform=transform,
                      dst_crs=crs, dst_nodata=nodata, resampling=Resampling.nearest)
            data = warped
        else:
            data[0, 0] = nodata
        with rasterio.open(tmp_path / factor.filename, "w", driver="GTiff", height=data.shape[0],
                           width=data.shape[1], count=1, dtype=data.dtype, crs=crs,
                           transform=transform, nodata=nodata) as dst:
            dst.write(data, 1)
    return tmp_path


def write_inventory(path, ratings, n=400, seed=1):
    """Label points flooded where the Elevation rating is above 3."""
    rng = np.random.default_rng(seed)
    rows, cols = rng.integers(1, SIZE - 1, (2, n))
    lon, lat = rasterio.transform.xy(TRANSFORM, rows, cols)
    flood = ratings[NAMES.index("Elevation"), rows, cols] > 3
    lines = [f"{x},{y},{int(f)}" for x, y, f in zip(lon, lat, flood)]
    path.write_text("\n".join(["longitude,latitude,flood", *lines]) + "\n")


def test_load_factors_masks_nodata_and_rates_everything_1_to_5(data_dir):
    ratings, _ = fc.load_factors(data_dir)
    assert ratings.shape == (10, SIZE, SIZE)
    assert set(np.unique(ratings[np.isfinite(ratings)])) == {1, 2, 3, 4, 5}
    others = [i for i, n in enumerate(NAMES) if n != "LULC"]
    assert np.isnan(ratings[others, 0, 0]).all()


def test_utm_layer_lands_on_the_right_cells(data_dir):
    ratings, _ = fc.load_factors(data_dir)
    lulc = ratings[NAMES.index("LULC")]
    expected = np.repeat(np.arange(SIZE) // 20 + 1, SIZE).reshape(SIZE, SIZE)
    valid = np.isfinite(lulc)
    assert valid.mean() > 0.95
    assert (lulc[valid] == expected[valid]).mean() > 0.95


def test_tpi_is_inverted_and_spi_and_twi_are_not(data_dir):
    ratings, _ = fc.load_factors(data_dir)
    for name, sign in (("SPI", 1), ("TWI", 1), ("TPI", -1)):
        with rasterio.open(data_dir / fc.FACTORS[name].filename) as src:
            raw = src.read(1, masked=True).filled(np.nan)
        layer = ratings[NAMES.index(name)]
        valid = np.isfinite(layer)
        assert sign * np.corrcoef(raw[valid], layer[valid])[0, 1] > 0.9


def test_missing_raster_is_an_error(data_dir):
    (data_dir / fc.FACTORS["Slope"].filename).unlink()
    with pytest.raises(FileNotFoundError, match="Slope_Reclass1.tif"):
        fc.load_factors(data_dir)


def test_natural_breaks_finds_the_gaps():
    values = np.concatenate([np.full(50, 0.0), np.full(5, 10.0), np.full(500, 20.0)])
    low, high = fc.natural_breaks(values, 3)
    assert 0 < low < 10 < high < 20


@pytest.mark.parametrize("scheme", ["spreadsheet", "equal"])
def test_weights_sum_to_one(scheme):
    assert fc.get_weights(scheme).sum() == pytest.approx(1)


def test_overlay_averages_available_layers_only():
    ratings = np.array([[[5.0, 5.0, np.nan]], [[1.0, np.nan, 1.0]]], "float32")
    score = fc.weighted_overlay(ratings, np.array([0.75, 0.25]))
    assert score[0, 0] == pytest.approx(4)
    assert score[0, 1] == pytest.approx(5)
    assert np.isnan(score[0, 2])  # only 25% of the weight is available


def test_map_command_writes_outputs(data_dir, tmp_path):
    out = tmp_path / "out"
    fc.main(["map", "--data-dir", str(data_dir), "--output-dir", str(out)])
    with rasterio.open(out / "overlay_equal_classes.tif") as src:
        assert src.crs.to_epsg() == 4326
        assert set(np.unique(src.read(1))) == {0, 1, 2, 3, 4}
    assert (out / "overlay_equal_map.png").stat().st_size > 0


def test_svm_recovers_a_known_rule(data_dir, tmp_path):
    ratings, profile = fc.load_factors(data_dir)
    write_inventory(tmp_path / "points.csv", ratings)
    X, y, block = fc.load_inventory(tmp_path / "points.csv", ratings, profile)
    model, metrics = fc.train(X, y, block, n_trials=5)
    assert metrics["auc_mean"] > 0.9
    drops = metrics["importance_auc_drop"]
    assert max(drops, key=drops.get) == "Elevation"

    score = fc.predict_score(model, ratings)
    np.testing.assert_allclose(score[50, :20], model.decision_function(ratings[:, 50, :20].T), rtol=1e-4)
    elevation = ratings[NAMES.index("Elevation")]
    assert np.nanmean(score[elevation == 5]) > np.nanmean(score[elevation == 1])


def test_svm_ignores_layers_that_already_show_flood_damage():
    rng = np.random.default_rng(0)
    X = rng.integers(1, 6, (100, 10)).astype(float)
    model = fc.make_svm(C=1, gamma=0.1).fit(X, X[:, NAMES.index("Elevation")] > 3)
    changed = X.copy()
    changed[:, [NAMES.index("LULC"), NAMES.index("NDVI")]] = 1
    np.testing.assert_array_equal(model.decision_function(X), model.decision_function(changed))


def test_svm_finds_nothing_in_random_labels(data_dir, tmp_path):
    ratings, profile = fc.load_factors(data_dir)
    write_inventory(tmp_path / "points.csv", ratings)
    X, y, block = fc.load_inventory(tmp_path / "points.csv", ratings, profile)
    y = np.random.default_rng(0).permutation(y)
    _, metrics = fc.train(X, y, block, n_trials=5)
    assert 0.35 < metrics["auc_mean"] < 0.65


@pytest.mark.parametrize(
    "text, message",
    [
        ("x,y\n1,2\n", "must have the columns"),
        ("longitude,latitude,flood\n77.2,32.2,2\n", "0 or 1"),
        ("longitude,latitude,flood\n77.2,oops,1\n", "0 or 1"),
        ("longitude,latitude,flood\n77.2,32.2,1\n77.2,32.2,0\n", "both flooded and not"),
    ],
)
def test_bad_inventory_is_rejected(data_dir, tmp_path, text, message):
    ratings, profile = fc.load_factors(data_dir)
    (tmp_path / "points.csv").write_text(text)
    with pytest.raises(ValueError, match=message):
        fc.load_inventory(tmp_path / "points.csv", ratings, profile)


def test_points_outside_the_area_and_duplicates_are_dropped(data_dir, tmp_path):
    ratings, profile = fc.load_factors(data_dir)
    (tmp_path / "points.csv").write_text(
        "longitude,latitude,flood\n10,10,1\n77.2,32.2,1\n77.2,32.2,1\n77.3,32.3,0\n"
    )
    X, y, block = fc.load_inventory(tmp_path / "points.csv", ratings, profile)
    assert X.shape == (2, 10)
    assert sorted(y) == [0, 1]


def test_clustered_points_are_rejected():
    y = np.array([0, 1] * 10)
    with pytest.raises(ValueError, match="at least 3 blocks"):
        fc.train(np.ones((20, 10)), y, np.zeros(20, int))


def test_flood_only_inventory_gets_background_points_away_from_floods(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "N_BACKGROUND", 50)
    ratings, profile = fc.load_factors(data_dir)
    path = tmp_path / "points.csv"
    path.write_text("longitude,latitude,flood\n77.1,32.1,1\n77.4,32.4,1\n")
    _, y, _ = fc.load_inventory(path, ratings, profile)
    assert (y.sum(), (y == 0).sum()) == (2, 50)

    lon, lat = np.array([77.1, 77.4]), np.array([32.1, 32.4])
    x, z = fc.sample_background(lon, lat, np.ones((SIZE, SIZE), bool), profile, seed=0)
    assert x.min() >= 77.1 and x.max() <= 77.4 and z.min() >= 32.1 and z.max() <= 32.4
    # 1 km is at least 0.0089 degrees in every direction
    assert np.hypot(x[:, None] - lon, z[:, None] - lat).min() > 0.0089


def test_bundled_flood_points_are_valid():
    table = np.genfromtxt(fc.FLOOD_POINTS, delimiter=",", names=True)
    sources = np.loadtxt(fc.FLOOD_POINTS, delimiter=",", dtype=str, skiprows=1, usecols=5)
    assert (sources == "HiFlo-DAT").sum() == 66
    assert (sources == "Sentinel-2").sum() == 65
    assert (table["flood"] == 1).all()
    assert ((table["longitude"] > 76.9) & (table["longitude"] < 77.9)).all()
    assert ((table["latitude"] > 31.7) & (table["latitude"] < 32.5)).all()
