import pandas as pd
import numpy as np
from pathlib import Path

SOURCE = "data/forecasting/REMS_Minute_Refined.csv"
OUTPUT_DIR = Path("data/forecasting/models")

HORIZON = 60
LAGS = [0, 1, 5]

SENSORS = [
    "ambient_temperature",
    "pressure",
    "relative_humidity",
    "humidity_sensor_temperature",
    "boom1_air_temperature",
    "boom2_air_temperature"
]

TARGETS = [
    "ambient_temperature",
    "pressure",
    "relative_humidity"
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading refined dataset...")
df = pd.read_csv(SOURCE)
df = df.sort_values("minute_id").reset_index(drop=True)

if df["minute_id"].duplicated().any():
    raise ValueError("Duplicate minute_id values found.")

sols = np.sort(df["sol"].unique())
n = len(sols)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_sols = set(sols[:train_end])
val_sols = set(sols[train_end:val_end])
test_sols = set(sols[val_end:])

print("\nChronological split:")
print(f"Training:   {min(train_sols)}–{max(train_sols)}")
print(f"Validation: {min(val_sols)}–{max(val_sols)}")
print(f"Testing:    {min(test_sols)}–{max(test_sols)}")

# Forecast origins.
origins = df[
    [
        "minute_id", "timestamp", "sol",
        "local_solar_hour", "local_solar_minute",
        "mixed_sol_minute"
    ]
].copy()

# Cyclical local solar time features.
solar_minutes = (
    origins["local_solar_hour"] * 60
    + origins["local_solar_minute"]
)

origins["solar_time_sin"] = np.sin(
    2 * np.pi * solar_minutes / 1440
)
origins["solar_time_cos"] = np.cos(
    2 * np.pi * solar_minutes / 1440
)

# Attach historical sensor values at each lag.
for lag in LAGS:
    historical = df[
        ["minute_id", "sol"] +
        [f"{s}_refined" for s in SENSORS] +
        [f"{s}_missing" for s in SENSORS] +
        [f"{s}_imputed" for s in SENSORS]
    ].copy()

    # Shift historical minute IDs forward so they match forecast origins.
    historical["minute_id"] += lag

    rename = {}
    for sensor in SENSORS:
        rename[f"{sensor}_refined"] = f"{sensor}_lag_{lag}"
        rename[f"{sensor}_missing"] = f"{sensor}_missing_lag_{lag}"
        rename[f"{sensor}_imputed"] = f"{sensor}_imputed_lag_{lag}"

    historical = historical.rename(columns=rename)

    origins = origins.merge(
        historical,
        on=["minute_id", "sol"],
        how="left",
        validate="one_to_one"
    )

# Attach actual future target measurements.
future = df[
    ["minute_id", "sol", "mixed_sol_minute"] + TARGETS
].copy()

future["minute_id"] -= HORIZON

future = future.rename(
    columns={
        "mixed_sol_minute": "future_mixed_sol_minute",
        **{t: f"{t}_future" for t in TARGETS}
    }
)

pairs = origins.merge(
    future,
    on=["minute_id", "sol"],
    how="inner",
    validate="one_to_one"
)

# Exclude ambiguous mixed-Sol origins and targets.
pairs = pairs[
    (pairs["mixed_sol_minute"] == 0) &
    (pairs["future_mixed_sol_minute"] == 0)
].copy()

# Record exact target timestamp.
pairs["forecast_origin_timestamp"] = pairs["timestamp"]
pairs["target_timestamp"] = (
    pairs["forecast_origin_timestamp"] + HORIZON * 60
)

# Split by forecast-origin Sol.
def assign_split(sol):
    if sol in train_sols:
        return "train"
    if sol in val_sols:
        return "validation"
    return "test"

pairs["split"] = pairs["sol"].map(assign_split)

# Remove identifiers and future information from predictor columns.
excluded = {
    "timestamp",
    "forecast_origin_timestamp",
    "target_timestamp",
    "minute_id",
    "sol",
    "split",
    "mixed_sol_minute",
    "future_mixed_sol_minute"
}

feature_columns = [
    c for c in pairs.columns
    if c not in excluded
    and not c.endswith("_future")
    and c not in TARGETS
]

print("\nCreating target-specific datasets...")

for target in TARGETS:
    target_col = f"{target}_future"

    # Only actual, measured future targets are accepted.
    output = pairs[pairs[target_col].notna()].copy()

    output = output[
        [
            "forecast_origin_timestamp",
            "target_timestamp",
            "minute_id",
            "sol",
            "split"
        ] + feature_columns + [target_col]
    ]

    output = output.rename(columns={target_col: "target"})

    path = OUTPUT_DIR / f"{target}_forecast_60min.csv"
    output.to_csv(path, index=False)

    print(f"\n{target}")
    print("File:", path)
    print("Total samples:", len(output))

    for split_name in ["train", "validation", "test"]:
        count = int((output["split"] == split_name).sum())
        print(f"{split_name:12s}: {count:,}")

    print("Missing target values:", output["target"].isna().sum())

    print("Missing historical feature values:",
          output[feature_columns].isna().sum().sum())

print("\nFORECASTING DATASET CREATION COMPLETE")
print("Output directory:", OUTPUT_DIR)
print("Horizon:", HORIZON, "minutes")
print("Historical lags:", LAGS)
print("Future target values are original measured values.")
print("No future sensor readings are used as predictors.")
