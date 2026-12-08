"""Download a Great Lakes subset of MERRA-2 aerosol data (M2T1NXAER) via NASA Harmony.

Examples (run from the repo root):

    # One year, May-August (default months):
    python scripts/download_merra2_subset.py --years 2023 2023

    # The whole study: baseline 2010-2022 plus 2023, May-August:
    python scripts/download_merra2_subset.py --years 2010 2023

    # A custom date range instead:
    python scripts/download_merra2_subset.py --start 2023-06-01 --stop 2023-07-01

Dates: the stop date is exclusive (stop 2023-07-01 ends at 30 June 23:30 UTC).

You need a free NASA Earthdata account, and you must have approved the
"NASA GESDISC DATA ARCHIVE" application on your Earthdata profile. Your
username and password are typed at the prompt (or read from the
EARTHDATA_USERNAME / EARTHDATA_PASSWORD environment variables) and are never
saved to disk by this script.

Files already present in --outdir are not downloaded again, so it is safe to
re-run the script after an interruption.
"""

import argparse
import getpass
import glob
import os
from datetime import date, datetime, timezone

from harmony import BBox, Client, Collection, Request

# MERRA-2 tavg1_2d_aer_Nx (M2T1NXAER) V5.12.4 at GES DISC.
COLLECTION_ID = "C1276812830-GES_DISC"

# (west, south, east, north) in degrees: the Great Lakes working box.
BBOX = (-93.0, 40.0, -75.0, 50.0)

VARIABLES = ["TOTEXTTAU", "DUSMASS25", "SSSMASS25", "BCSMASS", "OCSMASS", "SO4SMASS"]


def parse_date(text):
    """Parse YYYY-MM-DD into a timezone-aware UTC datetime."""
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def year_range(year, first_month, last_month):
    """Return (start, stop) dates covering first_month..last_month of one year.

    ``stop`` is the first day after the last month, so it is exclusive.
    """
    if not 1 <= first_month <= last_month <= 12:
        raise ValueError(f"Invalid month range: {first_month}-{last_month}")
    start = date(year, first_month, 1)
    if last_month == 12:
        stop = date(year + 1, 1, 1)
    else:
        stop = date(year, last_month + 1, 1)
    return start, stop


def expected_days(start, stop):
    """List the dates from start up to (not including) stop as YYYYMMDD strings."""
    n_days = (stop - start).days
    return [
        date.fromordinal(start.toordinal() + i).strftime("%Y%m%d") for i in range(n_days)
    ]


def missing_days(outdir, start, stop):
    """Return the YYYYMMDD strings in [start, stop) with no downloaded file yet."""
    missing = []
    for day in expected_days(start, stop):
        pattern = os.path.join(outdir, f"*Nx.{day}_subsetted.nc4")
        if not glob.glob(pattern):
            missing.append(day)
    return missing


def build_request(start, stop, variables):
    """Build the Harmony request for the Great Lakes box and date range."""
    if isinstance(start, date) and not isinstance(start, datetime):
        start = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
    if isinstance(stop, date) and not isinstance(stop, datetime):
        stop = datetime(stop.year, stop.month, stop.day, tzinfo=timezone.utc)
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


def download_range(client, start, stop, outdir, variables):
    """Submit one Harmony job for [start, stop) and download its files."""
    request = build_request(start, stop, variables)
    if not request.is_valid():
        raise ValueError("Harmony says the request is not valid; check dates and variables.")
    job_id = client.submit(request)
    print(f"  Submitted Harmony job {job_id}. Waiting for it to finish...")
    client.wait_for_processing(job_id, show_progress=True)
    os.makedirs(outdir, exist_ok=True)
    n_files = 0
    for future in client.download_all(job_id, directory=outdir, overwrite=True):
        future.result()
        n_files += 1
    return n_files


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="inclusive range of years, e.g. --years 2010 2023")
    parser.add_argument("--months", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        default=[5, 8], help="inclusive month range (default: 5 8 = May-August)")
    parser.add_argument("--start", help="custom start date, YYYY-MM-DD (use with --stop)")
    parser.add_argument("--stop", help="custom stop date, YYYY-MM-DD, exclusive")
    parser.add_argument("--outdir", default="data", help="folder for downloaded files")
    parser.add_argument("--all-variables", action="store_true",
                        help="request every variable instead of the six listed")
    args = parser.parse_args()

    variables = ["all"] if args.all_variables else VARIABLES

    if args.start and args.stop:
        ranges = [(parse_date(args.start).date(), parse_date(args.stop).date())]
    elif args.years:
        first_year, last_year = args.years
        if first_year > last_year:
            raise SystemExit("--years FIRST must not be larger than LAST")
        ranges = [year_range(y, *args.months) for y in range(first_year, last_year + 1)]
    else:
        raise SystemExit("Give either --years FIRST LAST or --start and --stop.")

    # Work out what is still missing before asking for a login.
    todo = []
    for start, stop in ranges:
        missing = missing_days(args.outdir, start, stop)
        if missing:
            todo.append((start, stop, len(missing)))
        else:
            print(f"{start} to {stop}: all files already present, skipping")
    if not todo:
        print("Nothing to download.")
        return

    client = get_client()
    failed = []
    for start, stop, n_missing in todo:
        print(f"{start} to {stop}: {n_missing} days missing, requesting...")
        try:
            n_files = download_range(client, start, stop, args.outdir, variables)
            print(f"  Downloaded {n_files} files")
        except Exception as error:  # keep going so one bad year does not stop the rest
            print(f"  FAILED: {error}")
            failed.append(start.year)

    if failed:
        print(f"\nFinished with problems. Re-run to retry these years: {sorted(set(failed))}")
    else:
        print("\nAll requested files downloaded.")


if __name__ == "__main__":
    main()