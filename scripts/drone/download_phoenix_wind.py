import requests
from pathlib import Path

BASE_URL = (
    "https://atmos.nmsu.edu/PDS/data/"
    "phxwnd_0001/DATA/"
)

OUTPUT_DIR = Path("data/raw/phoenix_wind")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "TELLTALE_01_30.TAB",
    "TELLTALE_31_90.TAB",
    "TELLTALE_91_151.TAB",
    "TELLTALE_01_30.LBL",
    "TELLTALE_31_90.LBL",
    "TELLTALE_91_151.LBL",
]

for filename in FILES:

    url = BASE_URL + filename

    output_file = OUTPUT_DIR / filename

    print(f"\nDownloading: {filename}")

    try:
        response = requests.get(
            url,
            timeout=120
        )

        response.raise_for_status()

        if not response.content:
            print("ERROR: Empty response.")
            continue

        output_file.write_bytes(response.content)

        print(f"Saved: {output_file}")
        print(f"Size: {len(response.content):,} bytes")

    except requests.exceptions.RequestException as error:

        print(f"Download failed: {filename}")
        print(error)

print("\n" + "=" * 55)
print("PHOENIX DATA DOWNLOAD FINISHED")
print("=" * 55)

print("\nDownloaded files:")

for file in OUTPUT_DIR.iterdir():

    if file.is_file():

        print(
            f"{file.name:30s} "
            f"{file.stat().st_size:,} bytes"
        )
