# Flood Susceptibility Mapping: Kullu district

Maps how prone each part of Kullu district, Himachal Pradesh, is to flooding, from
ten geographic factors. There are two methods:

- **Weighted overlay** combines the factors using fixed weights.
- **Support Vector Machine (SVM)** learns from where floods were recorded.

![Map from the SVM](docs/susceptibility_svm.png)

| Equal weights (default) | Spreadsheet weights |
|---|---|
| ![Map using equal weights](docs/susceptibility_equal_weights.png) | ![Map using the spreadsheet weights](docs/susceptibility_spreadsheet_weights.png) |

## Results

Tested against 38 distinct recorded flood locations and 500 random background points,
in areas the SVM was not trained on. An AUC of 0.5 is chance and 1.0 is perfect.

| Method | AUC over three seeds | Recorded floods in "very high" | Area in "very high" |
|---|---|---|---|
| SVM | 0.95 to 0.97 | 37 of 38 (trained on these) | 11% |
| Overlay, equal weights | 0.94 to 0.96 | 37 of 38 | 14% |
| Overlay, spreadsheet weights | 0.87 to 0.88 | 28 of 38 | 13% |

The SVM and the equal-weight overlay perform about the same. Both beat the spreadsheet
weights. Read these scores with care:

- **Background points are not confirmed dry.** They are random places at least 1 km from
  a recorded flood, so the scores show how well a map separates recorded floods from the
  wider landscape. They are not flood probabilities.
- **Floods are recorded where people live.** The source is mostly newspapers and
  government reports, so remote valleys are under-represented. Comparing only with
  places close to a road lowers the overlay AUCs to about 0.87 (equal) and 0.79
  (spreadsheet).
- **38 locations is a small sample**, all in Kullu and Manali tehsils.

## Usage

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

```bash
python final_code.py map
```

This weights every factor equally. Add `--weights spreadsheet` to use the spreadsheet
weights instead. To train the SVM on the bundled
flood records:

```bash
python final_code.py train
```

To use your own records, add the path to a CSV with these columns. Coordinates are WGS84
degrees and `flood` is 1 (flooded) or 0 (not flooded). If there are no 0 rows, random
background points are used. Each class must cover at least three separate areas of 0.1
degrees (about 10 km).

```csv
longitude,latitude,flood
77.1234,31.9876,1
77.4321,32.0123,0
```

Results go to `outputs/`: a score GeoTIFF, a four-class GeoTIFF and a PNG map. The SVM
also writes `svm_metrics.json`. `FSM.ipynb` shows both methods step by step.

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

The overlay weights all ten factors equally by default, because that matches recorded
floods better. These are the optional spreadsheet weights:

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

## Flood records

`Data/flood_points.csv` is adapted from **HiFlo-DAT**, a database of 128 floods in Kullu
and Manali tehsils from 1846 to 2020. It keeps the 66 events whose position is marked as
specific, and leaves out those marked generalised or unspecified. Several events share a
location, which leaves 38 distinct map cells. `event` is the HiFlo-DAT event number.

> Johnson, Richard (2025). 'HiFlo-DAT' Database. BathSPAdata. Dataset.
> https://doi.org/10.17870/bathspa.28053218.v1. Licensed under
> [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Known data issues

- **The spreadsheet does not describe these rasters.** It lists elevations of -13 to
  76 m, while Kullu is roughly 1,000 to 6,000 m. Its weights add up to 129 rather than
  100, their origin is not recorded, and equal weights match recorded floods better.
- **TWI has no data for about half of the district, and SPI for about a quarter.**
  Regenerating both from the elevation model would improve the map.
- **Elevation, slope, TPI, TWI and SPI have extra gaps west of 77.0°E.** They leave holes
  in the SVM map and the spreadsheet-weight map.
- **The LULC legend looks wrong.** Code 2 is listed as settlement but covers about 44%
  of the district.
- **`docs/KULLU2.png` is the original map** and is not produced by this code. It follows
  the elevation layer closely and matches the spreadsheet weights poorly.

## Files

- `Data/`: the ten factor rasters and the flood records
- `docs/Flood_Susceptibility_Factors.xlsx`: class ranges, ratings and weights
- `final_code.py`: the pipeline
- `tests/`: tests on small synthetic rasters
