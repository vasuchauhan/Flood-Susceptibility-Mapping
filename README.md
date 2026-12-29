# Flood Susceptibility Mapping: Kullu district

Maps how prone each part of Kullu district, Himachal Pradesh, is to flooding, from
ten geographic factors. There are two methods:

- **Weighted overlay** combines the factors using fixed weights. It works with the
  data in this repository.
- **Support Vector Machine (SVM)** learns from places that did and did not flood. It
  needs a flood inventory, which **this repository does not include**.

| Spreadsheet weights | Equal weights |
|---|---|
| ![Map using the spreadsheet weights](docs/susceptibility_spreadsheet_weights.png) | ![Map using equal weights](docs/susceptibility_equal_weights.png) |

Neither map has been checked against recorded floods. The choice of weights matters:
only 56% of cells get the same class in both.

## Usage

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

```bash
python final_code.py map
```

Add `--weights equal` to weight every factor the same. To train the SVM on your own
flood records:

```bash
python final_code.py train flood_inventory.csv
```

The CSV needs these columns, with coordinates in WGS84 degrees and `flood` set to 1
(flooded) or 0 (not flooded). Each class must cover at least three separate areas of
0.1 degrees (about 10 km).

```csv
longitude,latitude,flood
77.1234,31.9876,1
77.4321,32.0123,0
```

Results go to `outputs/`: a score GeoTIFF, a four-class GeoTIFF and a PNG map. The SVM
also writes `svm_metrics.json`. `FSM.ipynb` shows the overlay step by step.

To run the tests:

```bash
pip install pytest && python -m pytest
```

## Method

1. **Align.** Mask missing data and put every raster on the 30 m elevation grid. LULC
   and NDVI are in UTM 43N, the rest in WGS84.
2. **Rate.** Every factor uses ratings from 1 to 5, where 5 is the most flood-prone. SPI
   and TPI are stored as raw values, so they are split by natural breaks.
3. **Score.**
   - *Overlay:* the weighted mean of the ratings. Where a layer has a gap, the mean
     uses the remaining layers, provided they carry at least half of the total weight.
   - *SVM:* an RBF-kernel SVM tuned with Bayesian optimisation (Optuna). Accuracy is
     the ROC AUC on ~10 km blocks kept out of both training and tuning. Factor
     importance is how much the AUC drops when that factor is shuffled.
4. **Classify.** Split the score into very low, low, high and very high by natural breaks.

| Factor | Spreadsheet weight | Normalised |
|---|---|---|
| Stream Power Index (SPI) | 29.20 | 22.6% |
| Slope | 26.95 | 20.9% |
| Topographic Wetness Index (TWI) | 26.36 | 20.4% |
| Elevation | 13.42 | 10.4% |
| Topographic Position Index (TPI) | 13.12 | 10.2% |
| NDVI | 6.89 | 5.3% |
| Land use / land cover (LULC) | 6.54 | 5.1% |
| Drainage density | 3.21 | 2.5% |
| Distance from river | 2.11 | 1.6% |
| Distance from road | 1.39 | 1.1% |

## Known data issues

- **The spreadsheet does not describe these rasters.** It lists elevations of -13 to
  76 m, while Kullu is roughly 1,000 to 6,000 m. Its weights add up to 129 rather than
  100, and their origin is not recorded. Treat them as provisional.
- **TWI has no data for about half of the district, and SPI for about a quarter.**
  Regenerating both from the elevation model would improve the map.
- **Elevation, slope, TPI, TWI and SPI have extra gaps west of 77.0°E.** They leave holes
  in the map that uses the spreadsheet weights.
- **The LULC legend looks wrong.** Code 2 is listed as settlement but covers about 44%
  of the district.
- **`docs/KULLU2.png` is the original map** and is not produced by this code. It follows
  the elevation layer closely and matches the spreadsheet weights poorly.

## Files

- `Data/`: the ten factor rasters
- `docs/Flood_Susceptibility_Factors.xlsx`: class ranges, ratings and weights
- `final_code.py`: the pipeline
- `tests/`: tests on small synthetic rasters
