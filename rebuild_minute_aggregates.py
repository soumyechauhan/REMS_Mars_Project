import pandas as pd
import numpy as np
import re
from pathlib import Path

SOURCE = "data/processed/REMS_RMD_All_Data.csv"
PART_DIR = Path("data/forecasting/minute_parts_fixed")
OUTPUT = "data/forecasting/REMS_Minute_Aggregates_Fixed.csv"

PART_DIR.mkdir(parents=True, exist_ok=True)

sensors = [
    "ambient_temperature",
    "pressure",
    "relative_humidity",
    "humidity_sensor_temperature",
    "boom1_air_temperature",
    "boom2_air_temperature"
]

columns = ["sol", "timestamp", "lmst", *sensors]

def parse_lmst(value):
    match = re.search(r"M(\d{2}):(\d{2}):(\d{2})", str(value))
    if not match:
        return np.nan

    h, m, s = map(int, match.groups())
    return h * 3600 + m * 60 + s

# Remove old partial files from this rebuild directory only.
for f in PART_DIR.glob("part_*.csv"):
    f.unlink()

print("Reading original dataset in chunks...")

for index, chunk in enumerate(
    pd.read_csv(SOURCE, usecols=columns, chunksize=300000)
):
    chunk["timestamp"] = pd.to_numeric(
        chunk["timestamp"], errors="coerce"
    )
    chunk["sol"] = pd.to_numeric(
        chunk["sol"], errors="coerce"
    )

    chunk = chunk.dropna(subset=["timestamp", "sol"]).copy()

    chunk["minute_id"] = (
        chunk["timestamp"].astype("int64") // 60
    )

    chunk["local_solar_seconds"] = chunk["lmst"].map(parse_lmst)

    for col in sensors:
        chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

    grouped = chunk.groupby("minute_id", sort=True)

    result = grouped.size().to_frame("records")

    # Preserve the first actual Sol instead of averaging Sol values.
    result["sol_first"] = grouped["sol"].first()

    # Preserve the first available local solar time.
    result["local_seconds_first"] = (
        grouped["local_solar_seconds"].first()
    )

    # Track the number of different Sols represented in each minute.
    result["sol_nunique"] = grouped["sol"].nunique()

    for col in sensors:
        result[f"{col}_sum"] = grouped[col].sum()
        result[f"{col}_count"] = grouped[col].count()

    result.to_csv(PART_DIR / f"part_{index:03d}.csv")

    print(f"Processed chunk {index + 1}: {len(chunk):,} rows")

print("\nCombining partial aggregates...")

parts = [
    pd.read_csv(path, index_col="minute_id")
    for path in sorted(PART_DIR.glob("part_*.csv"))
]

combined = pd.concat(parts)

# Sum sensor totals and counts across chunks.
aggregated = combined.groupby(level=0).sum()

# Metadata is taken from the first available observation.
metadata = combined.groupby(level=0, sort=True).first()

result = pd.DataFrame(index=aggregated.index)
result.index.name = "minute_id"

result["timestamp"] = result.index * 60
result["records"] = aggregated["records"]

result["sol"] = metadata["sol_first"]
result["local_solar_seconds"] = metadata["local_seconds_first"]

result["mixed_sol_minute"] = (
    aggregated["sol_nunique"] > 1
).astype(int)

for col in sensors:
    result[col] = (
        aggregated[f"{col}_sum"]
        / aggregated[f"{col}_count"].replace(0, np.nan)
    )

result = result.reset_index()

result["local_solar_hour"] = (
    result["local_solar_seconds"] // 3600
)

result["local_solar_minute"] = (
    (result["local_solar_seconds"] % 3600) // 60
)

result.to_csv(OUTPUT, index=False)

print("\nFIXED DATASET CREATED")
print("File:", OUTPUT)
print("Minute records:", len(result))
print("Original observations represented:", result["records"].sum())
print("Unique Sols:", result["sol"].nunique())
print("Fractional Sol values:", (
    (result["sol"] - result["sol"].round()).abs() > 0.000001
).sum())
print("Mixed-Sol minutes:", result["mixed_sol_minute"].sum())

print("\nMISSING VALUES:")
print(result[sensors].isna().sum())

print("\nSOL DISTRIBUTION:")
print(result.groupby("sol").size().describe())

print("\nFIRST 5 ROWS:")
print(result.head().to_string(index=False))

print("\nFILE SIZE:")
print(f"{Path(OUTPUT).stat().st_size / (1024**2):.2f} MB")
