import pandas as pd
import numpy as np
from pathlib import Path

SOURCE = "data/forecasting/REMS_Minute_Aggregates_Fixed.csv"
OUTPUT = "data/forecasting/REMS_Minute_Refined.csv"

sensors = [
    "ambient_temperature",
    "pressure",
    "relative_humidity",
    "humidity_sensor_temperature",
    "boom1_air_temperature",
    "boom2_air_temperature"
]

print("Loading corrected minute dataset...")

df = pd.read_csv(SOURCE)

df = df.sort_values("minute_id").reset_index(drop=True)

# Check that the source contains the expected columns.
required = ["minute_id", "timestamp", "sol", "mixed_sol_minute"] + sensors

missing_columns = [c for c in required if c not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# Preserve original measurements and record missingness.
for col in sensors:
    df[col] = pd.to_numeric(df[col], errors="coerce")

    df[f"{col}_missing"] = df[col].isna().astype("int8")

    # Refined values begin as copies of the original measurements.
    df[f"{col}_refined"] = df[col].copy()

    # Identifies values estimated by this procedure.
    df[f"{col}_imputed"] = 0

print("\nOriginal missing values:")
print(df[sensors].isna().sum())

# Conservative causal filling:
# Fill at most 2 consecutive missing minutes.
# Only use the previous minute, within the same Sol.
# Never fill across mixed-Sol minutes or timestamp gaps.

minute_ids = df["minute_id"].to_numpy()
sols = df["sol"].to_numpy()
mixed = df["mixed_sol_minute"].to_numpy()

for col in sensors:

    values = df[col].to_numpy(dtype=float)
    refined = df[f"{col}_refined"].to_numpy(dtype=float)
    imputed = np.zeros(len(df), dtype=np.int8)

    consecutive_missing = 0

    for i in range(len(df)):

        if not np.isnan(values[i]):
            consecutive_missing = 0
            continue

        consecutive_missing += 1

        # Do not fill more than two consecutive missing minutes.
        if consecutive_missing > 2:
            continue

        if i == 0:
            continue

        # Require an immediately preceding minute.
        if minute_ids[i] - minute_ids[i - 1] != 1:
            continue

        # Never carry measurements across Sol boundaries.
        if sols[i] != sols[i - 1]:
            continue

        # Avoid using mixed-Sol minutes for filling.
        if mixed[i] == 1 or mixed[i - 1] == 1:
            continue

        previous_value = refined[i - 1]

        if not np.isnan(previous_value):
            refined[i] = previous_value
            imputed[i] = 1

    df[f"{col}_refined"] = refined
    df[f"{col}_imputed"] = imputed

# Save the refined dataset separately.
df.to_csv(OUTPUT, index=False)

print("\nREFINED DATASET CREATED")
print("File:", OUTPUT)
print("Total records:", len(df))
print("Unique Sols:", df["sol"].nunique())
print("Mixed-Sol minutes:", df["mixed_sol_minute"].sum())

print("\nIMPUTATION SUMMARY")

for col in sensors:
    print(
        f"{col:32s} "
        f"original missing: {df[f'{col}_missing'].sum():6d} | "
        f"imputed: {df[f'{col}_imputed'].sum():6d} | "
        f"remaining missing: {df[f'{col}_refined'].isna().sum():6d}"
    )

print("\nMISSING VALUES AFTER REFINEMENT:")
print(df[[f"{c}_refined" for c in sensors]].isna().sum())

print("\nFIRST 5 ROWS:")
print(
    df[
        ["sol", "timestamp", "minute_id"] +
        [f"{c}_refined" for c in sensors]
    ].head().to_string(index=False)
)

print("\nDATASET SIZE:")
print(f"{Path(OUTPUT).stat().st_size / (1024**2):.2f} MB")

print("\nOriginal source remains unchanged.")
