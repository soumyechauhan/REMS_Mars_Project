import os
import re
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/REMS_RMD_All_Data.csv"

OUTPUT_FILE = (
    "data/forecasting/"
    "REMS_Minute_Aggregates_3903_4967.csv"
)

START_SOL = 3903
END_SOL = 4967

CHUNK_SIZE = 300_000

SENSORS = [
    "ambient_temperature",
    "pressure",
    "relative_humidity",
    "humidity_sensor_temperature",
    "boom1_air_temperature",
    "boom2_air_temperature"
]

REQUIRED_COLUMNS = [
    "sol",
    "timestamp",
    "lmst"
] + SENSORS


# ============================================================
# LOCAL SOLAR TIME CONVERSION
# ============================================================

def convert_lmst(value):

    if pd.isna(value):
        return np.nan

    match = re.search(
        r"(\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)",
        str(value)
    )

    if not match:
        return np.nan

    hour = int(match.group(1))
    minute = int(match.group(2))
    second = float(match.group(3))

    return hour * 3600 + minute * 60 + second


# ============================================================
# INITIALIZATION
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(INPUT_FILE)

print("=" * 70)
print("REMS DATASET REFINEMENT")
print("=" * 70)

print(f"Input: {INPUT_FILE}")
print(f"Output: {OUTPUT_FILE}")

print(f"Selected Sol range: {START_SOL} - {END_SOL}")

partial_results = []

total_rows = 0
selected_rows = 0
invalid_rows = 0

# ============================================================
# CHUNKED DATA PROCESSING
# ============================================================

for chunk_number, chunk in enumerate(
    pd.read_csv(
        INPUT_FILE,
        usecols=REQUIRED_COLUMNS,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ),
    start=1
):

    total_rows += len(chunk)

    print(
        f"\nProcessing chunk {chunk_number} "
        f"| Rows: {len(chunk):,}"
    )

    # --------------------------------------------------------
    # Convert numerical columns
    # --------------------------------------------------------

    chunk["sol"] = pd.to_numeric(
        chunk["sol"],
        errors="coerce"
    )

    chunk["timestamp"] = pd.to_numeric(
        chunk["timestamp"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # Select requested Sol range
    # --------------------------------------------------------

    chunk = chunk[
        chunk["sol"].between(
            START_SOL,
            END_SOL,
            inclusive="both"
        )
    ].copy()

    # Remove invalid Sols and timestamps

    valid = (
        chunk["sol"].notna()
        & chunk["timestamp"].notna()
        & (chunk["sol"] % 1 == 0)
    )

    invalid_rows += (~valid).sum()

    chunk = chunk[valid].copy()

    if chunk.empty:
        continue

    chunk["sol"] = chunk["sol"].astype("int32")

    selected_rows += len(chunk)

    # --------------------------------------------------------
    # Convert sensor columns to numeric
    # --------------------------------------------------------

    for sensor in SENSORS:

        chunk[sensor] = pd.to_numeric(
            chunk[sensor],
            errors="coerce"
        )

        # Treat the REMS missing-data sentinel as missing.
        chunk[sensor] = chunk[sensor].replace(
            -999,
            np.nan
        )

    # --------------------------------------------------------
    # Generate minute identifier
    # --------------------------------------------------------

    chunk["minute_id"] = (
        chunk["timestamp"] // 60
    ).astype("int64")

    # --------------------------------------------------------
    # Convert LMST
    # --------------------------------------------------------

    chunk["local_solar_seconds"] = (
        chunk["lmst"].apply(convert_lmst)
    )

    # --------------------------------------------------------
    # Aggregate within each minute
    # --------------------------------------------------------

    aggregation = {

        "sol": [
            ("sol_min", "min"),
            ("sol_max", "max"),
            ("sol", "first")
        ],

        "timestamp": [
            ("timestamp", "min"),
            ("records", "count")
        ],

        "lmst": [
            ("lmst", "first")
        ],

        "local_solar_seconds": [
            ("local_solar_seconds", "first")
        ]
    }

    for sensor in SENSORS:

        aggregation[sensor] = [
            (f"{sensor}_sum", "sum"),
            (f"{sensor}_count", "count")
        ]

    agg_dict = {}

    for column, operations in aggregation.items():

        for output_name, operation in operations:

            agg_dict[output_name] = (
                column,
                operation
            )

    grouped = chunk.groupby(
        "minute_id",
        sort=False
    ).agg(**agg_dict)

    partial_results.append(grouped)

    print(
        f"Selected observations: {len(chunk):,}"
    )

# ============================================================
# COMBINE CHUNK AGGREGATES
# ============================================================

print("\nCombining chunk aggregates...")

if not partial_results:
    raise ValueError(
        "No valid observations found in the requested Sol range."
    )

combined = pd.concat(partial_results)

# Aggregate again because a minute may span two chunks.

sum_columns = [
    f"{sensor}_sum"
    for sensor in SENSORS
]

count_columns = [
    f"{sensor}_count"
    for sensor in SENSORS
]

final_aggregation = {

    "sol": "first",
    "sol_min": "min",
    "sol_max": "max",
    "timestamp": "min",
    "lmst": "first",
    "records": "sum",
    "local_solar_seconds": "first"
}

for column in sum_columns + count_columns:
    final_aggregation[column] = "sum"

final = combined.groupby(
    level=0,
    sort=True
).agg(final_aggregation)

# ============================================================
# CALCULATE SENSOR MEANS
# ============================================================

for sensor in SENSORS:

    final[sensor] = (
        final[f"{sensor}_sum"]
        / final[f"{sensor}_count"].replace(0, np.nan)
    )

# ============================================================
# MIXED SOL IDENTIFICATION
# ============================================================

final["mixed_sol_minute"] = (
    final["sol_min"] != final["sol_max"]
).astype("int8")

# ============================================================
# LOCAL SOLAR TIME FEATURES
# ============================================================

final["local_solar_hour"] = (
    final["local_solar_seconds"] // 3600
)

final["local_solar_minute"] = (
    (final["local_solar_seconds"] % 3600) // 60
)

# ============================================================
# FINAL DATASET
# ============================================================

final = final.reset_index()

final = final[
    [
        "sol",
        "timestamp",
        "lmst",
        "minute_id",
        "records",
        "local_solar_seconds",
        "mixed_sol_minute",
        "local_solar_hour",
        "local_solar_minute"
    ] + SENSORS
]

final = final.sort_values(
    ["timestamp", "minute_id"]
).reset_index(drop=True)

# ============================================================
# SAVE
# ============================================================

final.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("REFINEMENT COMPLETED")
print("=" * 70)

print(f"Total source rows: {total_rows:,}")
print(f"Selected observations: {selected_rows:,}")
print(f"Invalid rows removed: {invalid_rows:,}")

print(f"\nFinal minute records: {len(final):,}")

print(
    f"Minimum Sol: {final['sol'].min()}"
)

print(
    f"Maximum Sol: {final['sol'].max()}"
)

print(
    f"Unique Sols: {final['sol'].nunique():,}"
)

print(
    f"Total observations represented: "
    f"{final['records'].sum():,}"
)

print(
    f"Mixed-Sol minutes: "
    f"{final['mixed_sol_minute'].sum():,}"
)

print("\nMissing values:")

print(
    final[SENSORS].isna().sum()
)

print("\nSol distribution:")

print(
    final.groupby("sol").size().describe()
)

print("\nOutput file:")

print(OUTPUT_FILE)

print(
    f"Output size: "
    f"{os.path.getsize(OUTPUT_FILE) / (1024**3):.3f} GB"
)

print("\nFirst five records:")

print(final.head())

print("\n" + "=" * 70)
print("ALL PROCESSING FINISHED")
print("=" * 70)
