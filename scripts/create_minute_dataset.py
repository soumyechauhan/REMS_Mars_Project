import pandas as pd
import numpy as np
import re
from pathlib import Path

SOURCE = "data/processed/REMS_RMD_All_Data.csv"
PART_DIR = Path("data/forecasting/minute_parts")
OUTPUT = "data/forecasting/REMS_Minute_Aggregates.csv"

PART_DIR.mkdir(parents=True, exist_ok=True)

sensors = [
    "ambient_temperature",
    "pressure",
    "relative_humidity",
    "humidity_sensor_temperature",
    "boom1_air_temperature",
    "boom2_air_temperature"
]

columns = [
    "sol", "timestamp", "lmst",
    *sensors
]

def parse_lmst(value):
    match = re.search(
        r"M(\d{2}):(\d{2}):(\d{2})",
        str(value)
    )
    if not match:
        return np.nan

    h, m, s = map(int, match.groups())
    return h * 3600 + m * 60 + s

print("Reading original REMS dataset in chunks...")

for index, chunk in enumerate(
    pd.read_csv(
        SOURCE,
        usecols=columns,
        chunksize=300000
    )
):
    chunk["timestamp"] = pd.to_numeric(
        chunk["timestamp"], errors="coerce"
    )

    chunk = chunk.dropna(subset=["timestamp"])

    chunk["minute_id"] = (
        chunk["timestamp"].astype("int64") // 60
    )

    chunk["local_solar_seconds"] = (
        chunk["lmst"].map(parse_lmst)
    )

    for col in sensors:
        chunk[col] = pd.to_numeric(
            chunk[col], errors="coerce"
        )

    grouped = chunk.groupby("minute_id")

    result = grouped.size().to_frame("records")

    result["sol_sum"] = grouped["sol"].sum()
    result["sol_count"] = grouped["sol"].count()

    result["local_seconds_sum"] = (
        grouped["local_solar_seconds"].sum()
    )
    result["local_seconds_count"] = (
        grouped["local_solar_seconds"].count()
    )

    for col in sensors:
        result[f"{col}_sum"] = grouped[col].sum()
        result[f"{col}_count"] = grouped[col].count()

    result.to_csv(
        PART_DIR / f"part_{index:03d}.csv"
    )

    print(
        f"Processed chunk {index + 1}: "
        f"{len(chunk):,} records"
    )

print("\nCombining minute-level partial aggregates...")

parts = [
    pd.read_csv(path, index_col="minute_id")
    for path in sorted(PART_DIR.glob("part_*.csv"))
]

combined = pd.concat(parts)

aggregated = combined.groupby(level=0).sum()

result = pd.DataFrame(index=aggregated.index)

result.index.name = "minute_id"

result["timestamp"] = result.index * 60

result["records"] = aggregated["records"]

result["sol"] = (
    aggregated["sol_sum"] / aggregated["sol_count"]
)

result["local_solar_seconds"] = (
    aggregated["local_seconds_sum"]
    / aggregated["local_seconds_count"].replace(0, np.nan)
)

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

print("\nMINUTE DATASET CREATED")
print("File:", OUTPUT)
print("Available minutes:", f"{len(result):,}")
print("Original records represented:", f"{result['records'].sum():,}")

print("\nMISSING VALUES")
print(result[sensors].isna().sum())

print("\nFIRST 10 MINUTES")
print(result.head(10).to_string(index=False))

print("\nDATASET SIZE")
print(f"{Path(OUTPUT).stat().st_size / (1024**2):.2f} MB")
