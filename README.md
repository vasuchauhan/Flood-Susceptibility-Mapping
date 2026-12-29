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

Tested against 103 distinct flood locations and 500 random background points, in areas
the SVM was not trained on. An AUC of 0.5 is chance and 1.0 is perfect.

| Method | AUC over three seeds | Floods in "very high" | Area in "very high" |
|---|---|---|---|
| SVM | 0.98 | 100 of 103 (trained on these) | 8% |
| Overlay, equal weights | 0.98 | 101 of 103 | 18% |
| Overlay, spreadsheet weights | 0.89 to 0.90 | 58 of 103 | 11% |

**These scores mostly show that the maps find valley floors.** Picking out which part of a
valley floor gets damaged is much harder. In a separate check, an SVM trained only on
floods up to 2020 had to tell later flood damage from undamaged ground beside the same
rivers:

| Method | AUC, 2023 damage (45 points) | AUC, 2025 damage (13 points) |
|---|---|---|
| SVM | 0.81 | 0.67 |
| Overlay, equal weights | 0.77 (inflated, see below) | 0.67 |
| Overlay, spreadsheet weights | 0.54 | 0.56 |

Other limits:

- **The LULC and NDVI rasters were made after the July 2023 flood.** Most ground it
  stripped is already mapped as water or gravel. The SVM leaves both layers out for this
  reason. The overlays use them, which inflates their scores on 2023 damage.
- **Background points are not confirmed dry.** They are random places at least 1 km from
  a recorded flood, so the scores are not flood probabilities.
- **Both flood sources are partial.** HiFlo-DAT favours places where people report floods.
  The satellite method only finds vegetated riverbanks that were stripped bare.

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
2. **Rate.** Every factor uses ratings from 1 to 5, where 5 is the most flood-prone. TWI,
   SPI and TPI are stored as raw values, so they are split by natural breaks.
3. **Score.**
   - *Overlay:* the weighted mean of the ratings. Where a layer has a gap, the mean
     uses the remaining layers, provided they carry at least half of the total weight.
   - *SVM:* an RBF-kernel SVM on eight factors (all but LULC and NDVI), tuned with
     Bayesian optimisation (Optuna). Accuracy is the ROC AUC on ~10 km blocks kept out of
     both training and tuning. Factor importance is how much the AUC drops when that factor
     is shuffled.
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

`Data/flood_points.csv` combines two sources, named in its `source` column.

**HiFlo-DAT, 1846 to 2020 (66 events, 38 distinct map cells).** Adapted from a database of
128 floods in Kullu and Manali tehsils. Only events whose position is marked as specific
are kept. `event` is the HiFlo-DAT event number.

> Johnson, Richard (2025). 'HiFlo-DAT' Database. BathSPAdata. Dataset.
> https://doi.org/10.17870/bathspa.28053218.v1. Licensed under
> [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Sentinel-2, 2021 to 2025 (65 points).** Mapped by `derive_floods.py`, which compares
cloud-free autumn images from one year to the next. It finds riverbanks that were
vegetated and then stripped bare, joined to the channel and below 3,000 m. These are
image interpretations, not field reports.

| Year | Damaged riverbank | Points | When it happened |
|---|---|---|---|
| 2021 | 0.6 ha | 1 | not checked |
| 2022 | 0.7 ha | 1 | not checked |
| 2023 | 78.6 ha | 45 | 3 to 23 July, which spans the 9 to 11 July Beas flood |
| 2024 | 4.6 ha | 5 | 17 July to 16 August |
| 2025 | 16.8 ha | 13 | 21 August to 10 September |
| 2026 | none | 0 | |

The dates come from the last image before and the first clear image after the change. The
points were also checked by eye, and one 2025 site was rejected as building work.

Contains modified Copernicus Sentinel data 2020 to 2026.

## Rebuilding the data

TWI, SPI and the satellite flood points can be rebuilt from public data. This needs
internet access and takes about a minute per script.

```bash
pip install -r requirements-data.txt
```

```bash
python derive_terrain.py
```

```bash
python derive_floods.py
```

TWI and SPI use the Copernicus 30 m elevation model (GLO-30, © DLR e.V. 2010-2014 and ©
Airbus Defence and Space GmbH 2014-2018, provided under Copernicus by the European Union
and ESA). Water is routed over a wider area than the district, so rivers arrive with the
flow from their whole catchment.

## Known data issues

- **LULC and NDVI postdate the July 2023 flood**, as explained above. Versions made from
  images before July 2023 would let the SVM use them.
- **The spreadsheet's class ranges were recovered from the rasters.** The original ranges
  for elevation, slope and distance did not match this area. The last column of
  `docs/Flood_Susceptibility_Factors.xlsx` says how each range was found. The NDVI ranges
  could not be verified, and the drainage density values are not recorded.
- **The origin of the spreadsheet weights is not recorded**, and equal weights match
  recorded floods better.
- **Elevation, slope and TPI have gaps west of 77.0°E.** Scores there use the other layers.
- **`docs/KULLU2.png` is the original map** and is not produced by this code. It follows
  the elevation layer closely and matches the spreadsheet weights poorly.

## Files

- `Data/`: the ten factor rasters and the flood records
- `docs/Flood_Susceptibility_Factors.xlsx`: class ranges, ratings and weights
- `final_code.py`: the pipeline
- `derive_terrain.py`, `derive_floods.py`: rebuild TWI, SPI and the satellite flood points
- `tests/`: tests on small synthetic rasters
