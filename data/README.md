# Data access

Data files are not stored in this repository. They are large and are ignored by `.gitignore`.

## Dataset

MERRA-2 `M2T1NXAER` (`tavg1_2d_aer_Nx`), version 5.12.4, from the NASA GES DISC:
https://www.earthdata.nasa.gov/data/catalog/ges-disc-m2t1nxaer-5.12.4

## Steps

1. Create a free NASA Earthdata account at https://urs.earthdata.nasa.gov.
2. Find the collection above in Earthdata Search (https://search.earthdata.nasa.gov).
3. Request only what you need to keep downloads small:
   - Time: 2010-01-01 to 2023-08-31 (or a single month, e.g. June 2023, to start).
   - Area: about 40-50 N, 93-75 W.
   - Variables: `TOTEXTTAU`, `DUSMASS25`, `SSSMASS25`, `BCSMASS`, `OCSMASS`, `SO4SMASS`.
   Use the subsetting options if offered for the collection; otherwise global files are large.
4. Save the downloaded NetCDF files in this `data/` folder.

Do not commit data files, passwords, or API keys.

## Optional: Python download

The `earthaccess` package (installed by `environment.yml`) can search and download granules after `earthaccess.login()`. It downloads full global files, so test with a short time range first.
