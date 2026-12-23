import pandas as pd
from pathlib import Path

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------
REMS_FILE = Path("data/forecasting/REMS_Minute_Refined.csv")
SOLAR_FILE = Path("MSL_Sol_Solar_Longitude.xlsx")
OUTPUT_FILE = Path("data/forecasting/REMS_Minute_Seasonal.csv")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
print("Loading REMS dataset...")
rems = pd.read_csv(REMS_FILE)

print("Loading Mars solar longitude table...")
solar = pd.read_excel(
    SOLAR_FILE,
    sheet_name="Time table"
)

# --------------------------------------------------
# CLEAN AND VALIDATE SOLAR TABLE
# --------------------------------------------------
solar = solar[["Sol", "Solar longitude (deg)"]].copy()

solar["Sol"] = pd.to_numeric(solar["Sol"], errors="coerce")
solar["Solar longitude (deg)"] = pd.to_numeric(
    solar["Solar longitude (deg)"],
    errors="coerce"
)

solar = solar.dropna(
    subset=["Sol", "Solar longitude (deg)"]
)

solar["Sol"] = solar["Sol"].astype(int)

if solar["Sol"].duplicated().any():
    raise ValueError("Duplicate Sol values found in solar table.")

# --------------------------------------------------
# ASSIGN MARTIAN SEASON
# Northern hemisphere convention
# --------------------------------------------------
def get_mars_season(ls):
    ls = float(ls) % 360

    if 0 <= ls < 90:
        return "Spring"
    elif 90 <= ls < 180:
        return "Summer"
    elif 180 <= ls < 270:
        return "Autumn"
    else:
        return "Winter"

solar["mars_season"] = solar["Solar longitude (deg)"].apply(
    get_mars_season
)

# --------------------------------------------------
# CHECK SOL COVERAGE
# --------------------------------------------------
rems_sols = set(rems["sol"].dropna().astype(int).unique())
solar_sols = set(solar["Sol"].astype(int))

missing_sols = sorted(rems_sols - solar_sols)

if missing_sols:
    raise ValueError(
        f"Solar longitude missing for REMS Sols: {missing_sols}"
    )

# --------------------------------------------------
# MERGE
# --------------------------------------------------
rems["sol"] = rems["sol"].astype(int)

season_columns = solar.rename(
    columns={
        "Sol": "sol",
        "Solar longitude (deg)": "solar_longitude"
    }
)

season_columns = season_columns[
    ["sol", "solar_longitude", "mars_season"]
]

seasonal = rems.merge(
    season_columns,
    on="sol",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------
print("\n" + "=" * 65)
print("SEASONAL DATASET VALIDATION")
print("=" * 65)

print("Original REMS rows:", len(rems))
print("Seasonal REMS rows:", len(seasonal))
print("Unique Sols:", seasonal["sol"].nunique())

print("\nSolar longitude range:")
print(
    seasonal["solar_longitude"].min(),
    "to",
    seasonal["solar_longitude"].max()
)

print("\nSeason distribution:")
print(
    seasonal.groupby("mars_season")["sol"]
    .nunique()
    .to_string()
)

print("\nMissing solar longitude:")
print(seasonal["solar_longitude"].isna().sum())

print("\nSeason distribution by Sol:")
print(
    seasonal.groupby(["mars_season", "sol"])
    .size()
    .groupby(level=0)
    .count()
    .to_string()
)

print("\nFirst 10 records:")
print(
    seasonal[
        [
            "sol",
            "local_solar_hour",
            "local_solar_minute",
            "solar_longitude",
            "mars_season"
        ]
    ].head(10).to_string(index=False)
)

# --------------------------------------------------
# SAVE SEPARATE OUTPUT
# --------------------------------------------------
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
seasonal.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 65)
print("SEASONAL DATASET CREATED")
print("Output:", OUTPUT_FILE)
print("Size: {:.2f} MB".format(
    OUTPUT_FILE.stat().st_size / (1024 * 1024)
))
print("=" * 65)
