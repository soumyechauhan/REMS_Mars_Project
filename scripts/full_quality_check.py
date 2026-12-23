import pandas as pd

FILE = "data/processed/REMS_RMD_All_Data.csv"
CHUNK_SIZE = 300000

numeric_cols = [
    "ambient_temperature",
    "boom1_air_temperature",
    "boom2_air_temperature",
    "brightness_temperature",
    "relative_humidity",
    "humidity_sensor_temperature",
    "humidity_uncertainty_lower",
    "humidity_uncertainty_upper",
    "pressure",
    "pressure_uncertainty",
    "uv_a", "uv_b", "uv_c", "uv_abc", "uv_d", "uv_e"
]

confidence_cols = [
    "ground_temp_confidence",
    "boom1_confidence",
    "boom2_confidence",
    "ambient_temp_confidence",
    "uv_confidence",
    "humidity_confidence",
    "pressure_confidence",
]

stats = {
    col: {"count": 0, "min": float("inf"), "max": float("-inf")}
    for col in numeric_cols
}

missing = {}
confidence_counts = {col: {} for col in confidence_cols}
total_rows = 0

for chunk in pd.read_csv(
    FILE,
    chunksize=CHUNK_SIZE,
    low_memory=False
):
    total_rows += len(chunk)

    for col in numeric_cols:
        values = pd.to_numeric(chunk[col], errors="coerce").dropna()

        if len(values):
            stats[col]["count"] += len(values)
            stats[col]["min"] = min(stats[col]["min"], values.min())
            stats[col]["max"] = max(stats[col]["max"], values.max())

    for col in chunk.columns:
        missing[col] = missing.get(col, 0) + chunk[col].isna().sum()

    for col in confidence_cols:
        counts = chunk[col].astype(str).value_counts()

        for code, count in counts.items():
            confidence_counts[col][code] = (
                confidence_counts[col].get(code, 0) + count
            )

print("\nTOTAL ROWS:", total_rows)

print("\n========== FULL DATASET RANGES ==========")
for col, values in stats.items():
    print(
        f"{col:35} "
        f"count={values['count']:10} "
        f"min={values['min']:12.3f} "
        f"max={values['max']:12.3f}"
    )

print("\n========== MISSING VALUES ==========")
for col, count in sorted(missing.items(), key=lambda x: -x[1]):
    print(f"{col:35} {count}")

print("\n========== CONFIDENCE CODE COUNTS ==========")
for col, counts in confidence_counts.items():
    print(f"\n{col}")
    for code, count in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {code}: {count}")
