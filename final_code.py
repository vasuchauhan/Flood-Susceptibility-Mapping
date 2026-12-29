"""Flood susceptibility mapping for Kullu district.

Two ways to produce a map from the ten factor rasters in ``Data/``:

    python final_code.py map                  # weighted overlay, needs no labels
    python final_code.py train                # SVM, learns from observed floods

Every factor is put on a 1-5 rating where 5 is the most flood-prone.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import Resampling, reproject, transform as transform_coords
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
OUTPUT_DIR = ROOT / "outputs"
FLOOD_POINTS = DATA_DIR / "flood_points.csv"

REFERENCE = "Elevation"  # the raster whose grid every other layer is aligned to
CLASS_NAMES = ["Very low", "Low", "High", "Very high"]
CLASS_COLORS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

# A cell is mapped only if the layers present there carry at least this share of
# the total weight. Elevation, slope and TPI have gaps in the far west.
MIN_COVERAGE = 0.5

# Used when an inventory lists floods only: how many comparison points to draw,
# and how far they must be from every recorded flood.
N_BACKGROUND = 500
BACKGROUND_GAP_KM = 1.0


@dataclass(frozen=True)
class Factor:
    filename: str
    weight: float  # from docs/Flood_Susceptibility_Factors.xlsx, normalised on use
    # None: the raster already holds 1-5 ratings. Otherwise it holds raw values,
    # and this says which end of the range is flood-prone ("high" or "low").
    prone_end: str | None = None


FACTORS = {
    "Distance from road": Factor("Distance_from Road_Reclass1.tif", 1.39),
    "Drainage density": Factor("DD_Reclass1.tif", 3.21),
    "Distance from river": Factor("Distance_from_river_Reclass1.tif", 2.11),
    "Elevation": Factor("Elevation_Reclass1.tif", 13.42),
    "LULC": Factor("LULC_Reclassify1.tif", 6.54),
    "NDVI": Factor("NDVI_Reclass1.tif", 6.89),
    "Slope": Factor("Slope_Reclass1.tif", 26.95),
    "SPI": Factor("SPI.tif", 29.2, prone_end="high"),
    "TPI": Factor("TPI1.tif", 13.12, prone_end="low"),
    "TWI": Factor("TWI.tif", 26.36, prone_end="high"),
}

# The LULC and NDVI rasters were made from images taken after the July 2023 flood,
# so they already show the damage it did. An SVM given them would learn to spot
# flooded ground rather than flood-prone ground.
SVM_FACTORS = [name for name in FACTORS if name not in ("LULC", "NDVI")]


# --------------------------------------------------------------------- loading


def natural_breaks(values, n_classes):
    """Return the n_classes - 1 inner break points of a 1-D natural-breaks split."""
    values = values[np.isfinite(values)]
    if np.unique(values).size < n_classes:
        raise ValueError(f"Need at least {n_classes} distinct values to classify.")
    counts, edges = np.histogram(values, bins=2048)
    mids = (edges[:-1] + edges[1:]) / 2
    used = counts > 0
    start = np.quantile(values, (np.arange(n_classes) + 0.5) / n_classes)
    km = KMeans(n_classes, init=start.reshape(-1, 1), n_init=1)
    km.fit(mids[used].reshape(-1, 1), sample_weight=counts[used])
    centers = np.sort(km.cluster_centers_.ravel())
    return (centers[:-1] + centers[1:]) / 2


def classify(values, n_classes):
    """Classify into 1..n_classes by natural breaks, keeping NaN as NaN."""
    classes = np.digitize(values, natural_breaks(values, n_classes)) + 1.0
    return np.where(np.isfinite(values), classes, np.nan).astype("float32")


def load_factors(data_dir=DATA_DIR):
    """Read all factors onto one grid.

    Returns (ratings, profile): ratings has shape (factor, row, col) in FACTORS
    order, with NaN where a layer has no data.
    """
    data_dir = Path(data_dir)
    missing = [f.filename for f in FACTORS.values() if not (data_dir / f.filename).exists()]
    if missing:
        raise FileNotFoundError(f"Missing from {data_dir}: {', '.join(missing)}")

    with rasterio.open(data_dir / FACTORS[REFERENCE].filename) as ref:
        profile = {
            "driver": "GTiff",
            "height": ref.height,
            "width": ref.width,
            "count": 1,
            "crs": ref.crs,
            "transform": ref.transform,
        }

    ratings = np.full((len(FACTORS), profile["height"], profile["width"]), np.nan, "float32")
    for layer, (name, factor) in zip(ratings, FACTORS.items()):
        with rasterio.open(data_dir / factor.filename) as src:
            raw = src.read(1, masked=True).astype("float32").filled(np.nan)
            # Nearest neighbour: averaging would invent ratings between classes.
            reproject(
                raw,
                layer,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=profile["transform"],
                dst_crs=profile["crs"],
                dst_nodata=np.nan,
                resampling=Resampling.nearest,
            )
        if not np.isfinite(layer).any():
            raise ValueError(f"{name}: no valid cells overlap the {REFERENCE} grid.")
        if factor.prone_end:
            layer[:] = classify(layer, 5)
            if factor.prone_end == "low":
                layer[:] = 6 - layer
        elif np.nanmin(layer) < 1 or np.nanmax(layer) > 5:
            raise ValueError(f"{name}: expected ratings from 1 to 5.")
    return ratings, profile


# ------------------------------------------------------------ weighted overlay


def get_weights(scheme="equal"):
    """Return factor weights summing to 1."""
    if scheme == "equal":
        weights = np.ones(len(FACTORS))
    else:
        weights = np.array([f.weight for f in FACTORS.values()])
    return weights / weights.sum()


def covered(ratings, weights):
    """Mark the cells whose available layers carry enough of the total weight."""
    return np.tensordot(weights, np.isfinite(ratings), axes=1) >= MIN_COVERAGE


def weighted_overlay(ratings, weights):
    """Weighted mean rating per cell, over the layers available in that cell."""
    total = np.zeros(ratings.shape[1:])
    available = np.zeros(ratings.shape[1:])
    for layer, weight in zip(ratings, weights):
        valid = np.isfinite(layer)
        total[valid] += weight * layer[valid]
        available[valid] += weight
    score = np.full(total.shape, np.nan, "float32")
    np.divide(total, available, out=score, where=available >= MIN_COVERAGE, casting="same_kind")
    return score


# ------------------------------------------------------------------------- SVM


def sample_background(lon, lat, usable, profile, seed):
    """Draw random mapped cells from the area the flood points span.

    These are places with no recorded flood, not places known to stay dry.
    """
    rows, cols = np.nonzero(usable)
    order = np.random.default_rng(seed).permutation(rows.size)[: 20 * N_BACKGROUND]
    rows, cols = rows[order], cols[order]
    xs, ys = rasterio.transform.xy(profile["transform"], rows, cols)
    x, y = (np.asarray(v) for v in transform_coords(profile["crs"], "EPSG:4326", xs, ys))
    keep = (x >= lon.min()) & (x <= lon.max()) & (y >= lat.min()) & (y <= lat.max())
    east = (x[:, None] - lon) * 111.32 * np.cos(np.radians(lat.mean()))
    north = (y[:, None] - lat) * 110.9
    keep &= np.hypot(east, north).min(axis=1) >= BACKGROUND_GAP_KM
    if not keep.any():
        raise ValueError("No room for background points; add rows with flood = 0 instead.")
    return x[keep][:N_BACKGROUND], y[keep][:N_BACKGROUND]


def load_inventory(path, ratings, profile, seed=0):
    """Sample the factors at observed points.

    The CSV needs the columns longitude, latitude (WGS84) and flood (1 or 0). If
    it has no rows with flood = 0, random background points stand in for them.
    Returns (X, y, block), where block identifies the ~10 km square of each point.
    """
    table = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8-sig")
    table = np.atleast_1d(table)
    needed = {"longitude", "latitude", "flood"}
    if not needed <= set(table.dtype.names or ()):
        raise ValueError(f"{path} must have the columns: {', '.join(sorted(needed))}")
    lon, lat, y = table["longitude"], table["latitude"], table["flood"]
    if not (np.isfinite(lon) & np.isfinite(lat) & np.isin(y, (0, 1))).all():
        raise ValueError("Every row needs numeric coordinates and a flood value of 0 or 1.")

    usable = covered(ratings, get_weights("spreadsheet"))
    if y.all():
        bg_lon, bg_lat = sample_background(lon, lat, usable, profile, seed)
        print(f"No rows with flood = 0: comparing with {bg_lon.size} random background points.")
        lon, lat = np.append(lon, bg_lon), np.append(lat, bg_lat)
        y = np.append(y, np.zeros(bg_lon.size))

    xs, ys = transform_coords("EPSG:4326", profile["crs"], lon, lat)
    rows, cols = (np.asarray(v, int) for v in rowcol(profile["transform"], xs, ys))
    inside = (rows >= 0) & (rows < profile["height"]) & (cols >= 0) & (cols < profile["width"])
    inside[inside] = usable[rows[inside], cols[inside]]
    if not inside.all():
        print(f"Ignoring {(~inside).sum()} of {len(y)} points outside the mapped area.")

    # Points sharing a cell have identical features, so keep one per cell.
    cells, first = np.unique(
        np.stack([rows, cols, y.astype(int)])[:, inside], axis=1, return_index=True
    )
    if np.unique(cells[:2], axis=1).shape[1] < cells.shape[1]:
        raise ValueError("Some grid cells are labelled both flooded and not flooded.")
    rows, cols, y = cells
    block = np.floor(np.stack([lon, lat])[:, inside][:, first] / 0.1).astype(int)
    _, block = np.unique(block, axis=1, return_inverse=True)
    return ratings[:, rows, cols].T, y, block.ravel()


def make_svm(C, gamma):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.svm import SVC

    columns = [list(FACTORS).index(name) for name in SVM_FACTORS]
    return make_pipeline(
        ColumnTransformer([("svm_factors", "passthrough", columns)]),
        SimpleImputer(strategy="median", keep_empty_features=True),
        MinMaxScaler(),
        SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced"),
    )


def spatial_folds(y, block, seed, min_folds=2):
    """Folds that keep each ~10 km block whole, so test points are not neighbours
    of training points."""
    from sklearn.model_selection import StratifiedGroupKFold

    n_folds = min(5, *(np.unique(block[y == label]).size for label in (0, 1)))
    if n_folds < min_folds:
        raise ValueError(
            f"Flooded and non-flooded points must each cover at least {min_folds} blocks of 0.1 degrees."
        )
    folds = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    folds = list(folds.split(y, y, block))
    if any(np.unique(y[part]).size < 2 for fold in folds for part in fold):
        raise ValueError("Points are too clustered to give every fold both classes.")
    return folds


def tune(X, y, block, n_trials, seed):
    """Bayesian search for C and gamma, scored by spatially blocked ROC AUC."""
    import optuna
    from sklearn.model_selection import cross_val_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = spatial_folds(y, block, seed)

    def objective(trial):
        model = make_svm(
            trial.suggest_float("C", 0.01, 100, log=True),
            trial.suggest_float("gamma", 0.001, 10, log=True),
        )
        return cross_val_score(model, X, y, cv=folds, scoring="roc_auc").mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def train(X, y, block, n_trials=30, seed=0):
    """Tune and evaluate an SVM. Returns (model fitted on all points, metrics).

    Tuning is repeated inside each outer fold, so the reported AUC comes from
    blocks that influenced neither the fit nor the hyperparameters. The overlays
    are scored on the same blocks for comparison.
    """
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score

    aucs, drops = [], []
    overlays = {
        scheme: weighted_overlay(X.T[:, :, None], get_weights(scheme)).ravel()
        for scheme in ("spreadsheet", "equal")
    }
    overlay_aucs = {scheme: [] for scheme in overlays}
    for fit, test in spatial_folds(y, block, seed, min_folds=3):
        params = tune(X[fit], y[fit], block[fit], n_trials, seed)
        model = make_svm(**params).fit(X[fit], y[fit])
        aucs.append(roc_auc_score(y[test], model.decision_function(X[test])))
        for scheme, score in overlays.items():
            overlay_aucs[scheme].append(roc_auc_score(y[test], score[test]))
        drops.append(
            permutation_importance(
                model, X[test], y[test], scoring="roc_auc", n_repeats=10, random_state=seed
            ).importances_mean
        )

    params = tune(X, y, block, n_trials, seed)
    metrics = {
        "points": int(y.size),
        "flooded_points": int(y.sum()),
        "auc_mean": float(np.mean(aucs)),
        "auc_per_fold": [float(a) for a in aucs],
        "overlay_auc_mean": {scheme: float(np.mean(a)) for scheme, a in overlay_aucs.items()},
        "params": params,
        "importance_auc_drop": {
            name: float(drop)
            for name, drop in zip(FACTORS, np.mean(drops, axis=0))
            if name in SVM_FACTORS
        },
    }
    return make_svm(**params).fit(X, y), metrics


def predict_score(model, ratings):
    """SVM decision value per cell: higher is more susceptible. Not a probability."""
    mapped = covered(ratings, get_weights("spreadsheet"))
    # Ratings are whole numbers, so most cells repeat; score each combination once.
    digits = np.nan_to_num(ratings[:, mapped]).astype("int64")
    codes = 6 ** np.arange(len(digits)) @ digits
    _, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
    X = ratings[:, mapped][:, first].T
    chunks = [model.decision_function(X[i : i + 20000]) for i in range(0, len(X), 20000)]
    score = np.full(mapped.shape, np.nan, "float32")
    score[mapped] = np.concatenate(chunks)[inverse]
    return score


# ---------------------------------------------------------------------- output


def save_map(score, profile, output_dir, stem, title):
    """Write the score and four-class GeoTIFFs plus a PNG; return the class shares."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    classes = classify(score, len(CLASS_NAMES))
    shares = {n: float(np.mean(classes[np.isfinite(classes)] == i)) for i, n in enumerate(CLASS_NAMES, 1)}

    options = {**profile, "compress": "deflate"}
    with rasterio.open(
        output_dir / f"{stem}_score.tif", "w", **options, dtype="float32", nodata=np.nan
    ) as dst:
        dst.write(score, 1)
    with rasterio.open(
        output_dir / f"{stem}_classes.tif", "w", **options, dtype="uint8", nodata=0
    ) as dst:
        dst.write(np.nan_to_num(classes).astype("uint8"), 1)

    left, bottom, right, top = rasterio.transform.array_bounds(
        profile["height"], profile["width"], profile["transform"]
    )
    fig, ax = plt.subplots(figsize=(10, 8.4))
    ax.imshow(
        np.ma.masked_invalid(classes),
        cmap=ListedColormap(CLASS_COLORS),
        vmin=0.5,
        vmax=len(CLASS_NAMES) + 0.5,
        extent=(left, right, bottom, top),
        aspect=1 / np.cos(np.radians((top + bottom) / 2)) if profile["crs"].is_geographic else 1,
        interpolation="nearest",
    )
    handles = [
        Patch(facecolor=color, edgecolor="#898781", linewidth=0.5, label=f"{name} ({shares[name]:.0%})")
        for color, name in zip(CLASS_COLORS, CLASS_NAMES)
    ]
    ax.legend(handles=handles[::-1], title="Susceptibility (share of area)", loc="upper right", frameon=False)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / f"{stem}_map.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return shares


def main(argv=None):
    parser = argparse.ArgumentParser(description="Flood susceptibility mapping for Kullu district.")
    commands = parser.add_subparsers(dest="command", required=True)
    overlay = commands.add_parser("map", help="weighted overlay of the ten factors")
    overlay.add_argument("--weights", choices=["equal", "spreadsheet"], default="equal")
    svm = commands.add_parser("train", help="train an SVM on observed flood points and map it")
    svm.add_argument(
        "inventory",
        nargs="?",
        default=FLOOD_POINTS,
        help="CSV with the columns longitude, latitude, flood (default: Data/flood_points.csv)",
    )
    svm.add_argument("--trials", type=int, default=30, help="search steps per tuning run")
    svm.add_argument("--seed", type=int, default=0)
    for command in (overlay, svm):
        command.add_argument("--data-dir", type=Path, default=DATA_DIR)
        command.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    try:
        ratings, profile = load_factors(args.data_dir)
        if args.command == "map":
            weights = get_weights(args.weights)
            for name, weight in zip(FACTORS, weights):
                print(f"{name:20s} weight {weight:.3f}")
            score = weighted_overlay(ratings, weights)
            stem, title = f"overlay_{args.weights}", f"Flood susceptibility, Kullu district ({args.weights} weights)"
        else:
            points = load_inventory(args.inventory, ratings, profile, args.seed)
            model, metrics = train(*points, n_trials=args.trials, seed=args.seed)
            print(json.dumps(metrics, indent=2))
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "svm_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            score = predict_score(model, ratings)
            stem, title = "svm", "Flood susceptibility, Kullu district (SVM)"
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")

    for name, share in save_map(score, profile, args.output_dir, stem, title).items():
        print(f"{name:10s} {share:6.1%} of mapped area")
    print(f"Wrote {stem}_score.tif, {stem}_classes.tif and {stem}_map.png to {args.output_dir}")


if __name__ == "__main__":
    main()
