import pandas as pd
from pathlib import Path
import re

INPUT_DIR = Path("converted_csv")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "REMS_RMD_All_Data.csv"

columns = [
    "timestamp",
    "lmst",
    "ltst",
    "horizontal_wind_speed",
    "vertical_wind_speed",
    "wind_direction",
    "wind_confidence",
    "brightness_temperature",
    "brightness_temp_uncertainty_1",
    "brightness_temp_uncertainty_2",
    "ground_temp_confidence",
    "boom1_air_temperature",
    "boom1_confidence",
    "boom2_air_temperature",
    "boom2_confidence",
    "ambient_temperature",
    "ambient_temp_confidence",
    "uv_a",
    "uv_b",
    "uv_c",
    "uv_abc",
    "uv_d",
    "uv_e",
    "uv_a_uncertainty",
    "uv_b_uncertainty",
    "uv_c_uncertainty",
    "uv_abc_uncertainty",
    "uv_d_uncertainty",
    "uv_e_uncertainty",
    "uv_confidence",
    "relative_humidity",
    "humidity_sensor_temperature",
    "humidity_uncertainty_lower",
    "humidity_uncertainty_upper",
    "atmospheric_relative_humidity",
    "humidity_confidence",
    "pressure_configuration",
    "pressure",
    "pressure_uncertainty",
    "pressure_confidence"
]

numeric_columns = [
    "timestamp",
    "horizontal_wind_speed",
    "vertical_wind_speed",
    "wind_direction",
    "brightness_temperature",
    "brightness_temp_uncertainty_1",
    "brightness_temp_uncertainty_2",
    "boom1_air_temperature",
    "boom2_air_temperature",
    "ambient_temperature",
    "uv_a", "uv_b", "uv_c", "uv_abc", "uv_d", "uv_e",
    "uv_a_uncertainty", "uv_b_uncertainty",
    "uv_c_uncertainty", "uv_abc_uncertainty",
    "uv_d_uncertainty", "uv_e_uncertainty",
    "relative_humidity",
    "humidity_sensor_temperature",
    "humidity_uncertainty_lower",
    "humidity_uncertainty_upper",
    "atmospheric_relative_humidity",
    "pressure",
    "pressure_uncertainty"
]

files = sorted(INPUT_DIR.rglob("*RMD*.csv"))

print("Total RMD files:", len(files))

if not files:
    raise SystemExit("No RMD CSV files found!")

if OUTPUT_FILE.exists():
    OUTPUT_FILE.unlink()

total_rows = 0
failed_files = []

for file_number, file in enumerate(files, 1):

    match = re.search(r"SOL(\d+)", str(file), re.I)
    sol = int(match.group(1)) if match else None

    try:
        for chunk in pd.read_csv(
            file,
            header=None,
            names=columns,
            dtype=str,
            chunksize=100000,
            skipinitialspace=True,
            on_bad_lines="error"
        ):

            # Remove surrounding whitespace
            for col in columns:
                chunk[col] = chunk[col].str.strip()

            # Convert numeric fields
            for col in numeric_columns:
                chunk[col] = pd.to_numeric(
                    chunk[col].replace(
                        ["-999.00", "-999", "XXXX", "NULL", "UNK"],
                        pd.NA
                    ),
                    errors="coerce"
                )

            # Preserve Martian day and source information
            chunk.insert(0, "sol", sol)
            chunk["source_file"] = file.name

            chunk.to_csv(
                OUTPUT_FILE,
                mode="a",
                header=not OUTPUT_FILE.exists()
                    if total_rows == 0 else False,
                index=False
            )

            total_rows += len(chunk)

        print(
            f"[{file_number}/{len(files)}] "
            f"Processed {file.name}"
        )

    except Exception as e:
        failed_files.append((str(file), str(e)))
        print("FAILED:", file, e)

print("\n========== DATASET SUMMARY ==========")
print("Files found:", len(files))
print("Rows processed:", total_rows)
print("Failed files:", len(failed_files))
print("Output:", OUTPUT_FILE)

if failed_files:
    print("\nFailed file details:")
    for name, error in failed_files:
        print(name, error)
