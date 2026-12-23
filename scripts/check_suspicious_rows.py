import pandas as pd

FILE = "data/processed/REMS_RMD_All_Data.csv"

columns = [
    "sol",
    "timestamp",
    "lmst",
    "ambient_temperature",
    "ambient_temp_confidence",
    "boom1_air_temperature",
    "boom1_confidence",
    "boom2_air_temperature",
    "boom2_confidence",
    "relative_humidity",
    "humidity_sensor_temperature",
    "humidity_uncertainty_lower",
    "humidity_uncertainty_upper",
    "humidity_confidence",
    "pressure",
    "pressure_confidence",
]

lowest_temp = []
highest_humidity_uncertainty = []
lowest_boom2 = []

for chunk in pd.read_csv(
    FILE,
    usecols=columns,
    chunksize=300000,
    low_memory=False
):
    chunk["ambient_temperature"] = pd.to_numeric(
        chunk["ambient_temperature"], errors="coerce"
    )

    chunk["humidity_uncertainty_upper"] = pd.to_numeric(
        chunk["humidity_uncertainty_upper"], errors="coerce"
    )

    chunk["boom2_air_temperature"] = pd.to_numeric(
        chunk["boom2_air_temperature"], errors="coerce"
    )

    lowest_temp.append(
        chunk.nsmallest(10, "ambient_temperature")
    )

    highest_humidity_uncertainty.append(
        chunk.nlargest(10, "humidity_uncertainty_upper")
    )

    lowest_boom2.append(
        chunk.nsmallest(10, "boom2_air_temperature")
    )

print("\n===== LOWEST AMBIENT TEMPERATURES =====")
print(
    pd.concat(lowest_temp)
    .nsmallest(20, "ambient_temperature")
    .to_string(index=False)
)

print("\n===== HIGHEST HUMIDITY UNCERTAINTIES =====")
print(
    pd.concat(highest_humidity_uncertainty)
    .nlargest(20, "humidity_uncertainty_upper")
    .to_string(index=False)
)

print("\n===== LOWEST BOOM 2 TEMPERATURES =====")
print(
    pd.concat(lowest_boom2)
    .nsmallest(20, "boom2_air_temperature")
    .to_string(index=False)
)
