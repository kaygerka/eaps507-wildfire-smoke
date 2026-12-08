# How did the 2023 Canadian wildfire smoke season change aerosol optical depth and surface PM2.5 over the Great Lakes?

EAPS 507 final project (Purdue University), Kayli Gerka.

## Question
How did the 2023 Canadian wildfire smoke season change aerosol optical depth (AOD) and surface PM2.5 over the Great Lakes region (40–50°N, 93–75°W) compared with the 2010–2022 average?

## Data
- **Source:** NASA MERRA-2 `M2T1NXAER` (tavg1_2d_aer_Nx), V5.12.4, from the NASA GES DISC, accessed through the NASA Harmony subsetting service.
- **Resolution and coverage:** hourly, 0.5° × 0.625° grid; May–August of 2010–2023 (1,722 daily files) over the Great Lakes box.
- **Variables:**

| Variable | Description | Units |
|---|---|---|
| `TOTEXTTAU` | Total aerosol extinction AOD at 550 nm | unitless |
| `DUSMASS25`, `SSSMASS25` | Dust and sea salt surface mass concentration (PM2.5) | kg m⁻³ |
| `BCSMASS`, `OCSMASS`, `SO4SMASS` | Black carbon, organic carbon, sulfate surface mass | kg m⁻³ |

- **Derived PM2.5** (µg m⁻³) = 1e9 × (DUSMASS25 + SSSMASS25 + BCSMASS + 1.4·OCSMASS + 1.375·SO4SMASS). This follows the standard MERRA-2 recipe and is model-derived, not a measurement.
- The data files are **not included** in this repository because of their size. See `data/README.md`.

## Setup
```bash
git clone https://github.com/kaygerka/eaps507-wildfire-smoke.git
cd eaps507-wildfire-smoke
conda env create -f environment.yml
conda activate great-lakes-smoke
```
You need a free [NASA Earthdata](https://urs.earthdata.nasa.gov/) account, and you must approve the "NASA GESDISC DATA ARCHIVE" application in your Earthdata profile. **Never commit your username or password.** The script prompts for them or reads `EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD` from your environment.

## Run order
1. Download the data (about 1,700 files, a few hundred MB; takes a while):
   ```bash
   python scripts/download_merra2_subset.py --years 2010 2023
   ```
   Re-running skips files you already have.
2. Run the tests:
   ```bash
   pytest
   ```
3. Run `notebooks/final_analysis.ipynb` top to bottom. Opening all the files takes a few minutes. Figures are saved to `figures/`.

## Repository layout
- `scripts/download_merra2_subset.py`: Harmony download script
- `src/analysis_tools.py`: documented analysis functions used by the notebook
- `tests/test_analysis_tools.py`: unit tests (normal, error, and vectorized cases)
- `notebooks/final_analysis.ipynb`: full analysis, figures, and interpretation
- `figures/`: output figures
- `data/`: downloaded files (git-ignored)

## Method (short)
Hourly data are averaged to daily means. A daily climatology (mean and standard deviation by calendar day) is built from 2010–2022 and used to compute 2023 anomalies and z-scores. Regional means are area-weighted by cos(latitude). June 2023 is compared with the 13 baseline Junes using a prediction-interval t-test and percentile rank. A sensitivity run excludes the far-eastern strip (lon > −78°), where the smoke is strongest.

## Main results
- June 2023 regional mean AOD was **0.489** vs. a 2010–2022 June mean of 0.171 (about 2.9×; t = 11.07, p < 0.0001).
- June 2023 PM2.5 was **61.2 µg m⁻³** vs. 10.2 µg m⁻³ (about 6×; t = 37.86, p < 0.0001).
- Without the far-eastern strip, AOD was 0.436 vs. 0.172 and PM2.5 was 43.3 vs. 10.2 µg m⁻³, so the result is robust to region choice.
- The anomaly was strongest in the northeast of the region, closest to the Quebec fires.

## Limitations
MERRA-2 PM2.5 is modeled, not measured, and overestimates near the fires. Only 13 baseline years are available, and the t-test assumes roughly normal, independent yearly values. The grid is coarse compared with smoke plumes. See the notebook for details. Next step: compare against EPA AirNow monitors and satellite AOD.

## Sanity checks
The notebook includes five checks: complete and unique hourly time axis, grid inside the requested box, no negative values, PM2.5 shape and range, and baseline anomalies averaging to zero.