# How Unusual Was the 2023 Canadian Wildfire Smoke Season over the Great Lakes?

EAPS 507 final project: a reproducible analysis of MERRA-2 aerosol data.

## Question

How did the 2023 Canadian wildfire smoke season change aerosol optical depth (AOD) and surface PM2.5 over the Great Lakes region compared with the 2010-2022 average?

In June 2023, smoke from Canadian fires caused some of the worst air quality in decades across the Midwest. This project measures how far 2023 departed from a normal year.

## Data

- **Dataset:** NASA MERRA-2 `M2T1NXAER` (`tavg1_2d_aer_Nx`), hourly, 0.625 x 0.5 degrees, distributed by NASA GES DISC.
- **Variables:** `TOTEXTTAU` (AOD at 550 nm), and surface mass concentrations `DUSMASS25`, `SSSMASS25`, `BCSMASS`, `OCSMASS`, `SO4SMASS` (kg m-3).
- **Region:** Great Lakes, about 40-50 N and 93-75 W.
- **Period:** 2023 compared with a 2010-2022 baseline.
- **Access:** see [data/README.md](data/README.md). Data files are not stored in this repository.

## Setup

```bash
conda env create -f environment.yml
conda activate great-lakes-smoke
```

You also need a free NASA Earthdata account (https://urs.earthdata.nasa.gov) to download the data.

## How to run

1. Download the data following `data/README.md` and place the files in `data/`.
2. Run the tests: `pytest`
3. Open `notebooks/final_analysis.ipynb` and run all cells in order.

## Repository structure

```
README.md
environment.yml
pytest.ini
notebooks/final_analysis.ipynb   analysis and figures
src/analysis_tools.py            reusable functions
tests/test_analysis_tools.py     tests for the functions
figures/                         saved figures
data/README.md                   data access instructions
```

## Method summary

1. Subset MERRA-2 to the Great Lakes box and derive surface PM2.5 from the aerosol species.
2. Average hourly data to daily means.
3. Build a daily climatology (mean and standard deviation) from 2010-2022.
4. Compute 2023 anomalies and z-scores.
5. Compare the June 2023 mean with the 13 baseline June means (percentile rank).

## Results

_To be added after the analysis._

## Limitations

_To be added. Known issue: MERRA-2 PM2.5 is derived from modeled aerosol species, not measured at the surface._

## Data citation

Global Modeling and Assimilation Office (GMAO), MERRA-2 tavg1_2d_aer_Nx: 2d, 1-Hourly, Time-averaged, Single-Level, Assimilation, Aerosol Diagnostics V5.12.4, NASA GES DISC.
