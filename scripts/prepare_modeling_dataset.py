import os
import numpy as np
import pandas as pd

# ==========================================
# FILE PATHS
# ==========================================

REMS_PATH = (
    "data/forecasting/"
    "REMS_Minute_Aggregates_3903_4967.csv"
)

SOLAR_PATH = "MSL_Sol_Solar_Longitude.xlsx"

OUTPUT_PATH = (
    "data/forecasting/"
    "REMS_Modeling_Dataset.csv"
)

# ==========================================
# LOAD REMS DATA
# ==========================================

print("\nLoading REMS dataset...")

rems = pd.read_csv(REMS_PATH)

print("REMS shape:", rems.shape)

# ==========================================
# LOAD SOLAR LONGITUDE DATA
# ==========================================

print("\nLoading solar longitude data...")

solar = pd.read_excel(
    SOLAR_PATH,
    sheet_name="Time table"
)

solar = solar.rename(
    columns={
        "Sol": "sol",
        "Solar longitude (deg)": "solar_longitude"
    }
)

solar = solar[
    ["sol", "solar_longitude"]
].copy()

solar["sol"] = pd.to_numeric(
    solar["sol"],
    errors="coerce"
)

solar["solar_longitude"] = pd.to_numeric(
    solar["solar_longitude"],
    errors="coerce"
)

solar = solar.dropna(
    subset=["sol", "solar_longitude"]
)

solar["sol"] = solar["sol"].astype(int)

solar = solar.drop_duplicates(
    subset=["sol"]
)

print("Solar table shape:", solar.shape)

# ==========================================
# MERGE USING SOL
# ==========================================

print("\nMerging REMS and solar data...")

df = rems.merge(
    solar,
    on="sol",
    how="left",
    validate="many_to_one"
)

print("Merged shape:", df.shape)

# ==========================================
# CHECK MISSING SOLAR LONGITUDE
# ==========================================

missing_ls = df["solar_longitude"].isna().sum()

print("\nMissing solar longitude records:", missing_ls)

if missing_ls > 0:
    missing_sols = sorted(
        df.loc[
            df["solar_longitude"].isna(),
            "sol"
        ].unique()
    )

    print("Sols missing solar longitude:", missing_sols)

    raise ValueError(
        "Some REMS Sols have no matching solar longitude."
    )

# ==========================================
# CREATE DAILY CYCLIC FEATURES
# ==========================================

MARTIAN_SOL_SECONDS = 88775.244

df["time_sin"] = np.sin(
    2 * np.pi *
    df["local_solar_seconds"] /
    MARTIAN_SOL_SECONDS
)

df["time_cos"] = np.cos(
    2 * np.pi *
    df["local_solar_seconds"] /
    MARTIAN_SOL_SECONDS
)

# ==========================================
# CREATE SEASONAL CYCLIC FEATURES
# ==========================================

df["season_sin"] = np.sin(
    2 * np.pi *
    df["solar_longitude"] / 360
)

df["season_cos"] = np.cos(
    2 * np.pi *
    df["solar_longitude"] / 360
)

# ==========================================
# SORT DATA
# ==========================================

df = df.sort_values(
    ["sol", "local_solar_seconds"]
).reset_index(drop=True)

# ==========================================
# SAVE DATASET
# ==========================================

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

df.to_csv(
    OUTPUT_PATH,
    index=False
)

# ==========================================
# FINAL REPORT
# ==========================================

print("\n" + "=" * 60)
print("MODELLING DATASET CREATED")
print("=" * 60)

print("Output:", OUTPUT_PATH)

print("Total records:", len(df))

print(
    "Sol range:",
    df["sol"].min(),
    "to",
    df["sol"].max()
)

print("Unique Sols:", df["sol"].nunique())

print("\nSolar longitude range:")

print(
    df["solar_longitude"].min(),
    "to",
    df["solar_longitude"].max()
)

print("\nMissing target values:")

targets = [
    "ambient_temperature",
    "pressure",
    "relative_humidity"
]

print(df[targets].isnull().sum())

print("\nFinal columns:")

print(df.columns.tolist())

print("\nFirst five records:")

print(df.head().to_string(index=False))

print("\nDataset preparation completed successfully.")
