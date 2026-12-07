"""Download a Great Lakes subset of MERRA-2 aerosol data (M2T1NXAER) via NASA Harmony.

Usage (run from the repo root or the data/ folder; files go to --outdir):

    python scripts/download_merra2_subset.py --start 2023-06-01 --stop 2023-06-30 --outdir data

You need a free NASA Earthdata account. Your username and password are typed at
the prompt (or read from the EARTHDATA_USERNAME / EARTHDATA_PASSWORD environment
variables) and are never saved to disk by this script.
"""

import argparse
import getpass
import os
from datetime import datetime, timezone

from harmony import BBox, Client, Collection, Request

# MERRA-2 tavg1_2d_aer_Nx (M2T1NXAER) V5.12.4 at GES DISC.
COLLECTION_ID = "C1276812830-GES_DISC"

# (west, south, east, north) in degrees: the Great Lakes working box.
BBOX = (-93.0, 40.0, -75.0, 50.0)

VARIABLES = ["TOTEXTTAU", "DUSMASS25", "SSSMASS25", "BCSMASS", "OCSMASS", "SO4SMASS"]


def parse_date(text):
    """Parse YYYY-MM-DD into a timezone-aware UTC datetime."""
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def build_request(start, stop, variables):
    """Build the Harmony request for the Great Lakes box and date range."""
    return Request(
        collection=Collection(id=COLLECTION_ID),
        spatial=BBox(*BBOX),
        temporal={"start": start, "stop": stop},
        variables=variables,
        format="application/x-netcdf4",
    )


def get_client():
    """Create a Harmony client, asking for Earthdata credentials if needed."""
    username = os.environ.get("EARTHDATA_USERNAME") or input("Earthdata username: ")
    password = os.environ.get("EARTHDATA_PASSWORD") or getpass.getpass("Earthdata password: ")
    return Client(auth=(username, password))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2023-06-01", help="start date, YYYY-MM-DD")
    parser.add_argument("--stop", default="2023-06-30", help="stop date, YYYY-MM-DD")
    parser.add_argument("--outdir", default="data", help="folder for downloaded files")
    parser.add_argument(
        "--all-variables",
        action="store_true",
        help="request every variable instead of the six listed (use if variable names are rejected)",
    )
    args = parser.parse_args()

    variables = ["all"] if args.all_variables else VARIABLES
    request = build_request(parse_date(args.start), parse_date(args.stop), variables)
    if not request.is_valid():
        raise SystemExit("Harmony says the request is not valid; check the dates and variables.")

    client = get_client()
    job_id = client.submit(request)
    print(f"Submitted Harmony job {job_id}. Waiting for it to finish...")
    client.wait_for_processing(job_id, show_progress=True)

    os.makedirs(args.outdir, exist_ok=True)
    for future in client.download_all(job_id, directory=args.outdir, overwrite=True):
        print("Downloaded", future.result())


if __name__ == "__main__":
    main()
