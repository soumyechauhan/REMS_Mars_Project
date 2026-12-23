import os
import sys
import numpy as np
import pandas as pd

# ==========================================================
# MARS CLIMATE DATABASE 6.2
# GALE CRATER ATMOSPHERIC ALTITUDE DATASET
# ==========================================================

# MCD Python interface location
MCD_PYTHON_PATH = os.path.expanduser(
    "~/MCD/mcd-python"
)

sys.path.insert(0, MCD_PYTHON_PATH)

try:
    from mcd import mcd_class
except ImportError as e:
    raise ImportError(
        "MCD Python interface not found. "
        "Install and compile the MCD interface first."
    ) from e


# ==========================================================
# LOCATION: GALE CRATER
# ==========================================================

LATITUDE = -4.59
LONGITUDE = 137.44

# Drone maximum altitude: 25 feet
MAX_ALTITUDE = 7.62

ALTITUDES = np.arange(0, MAX_ALTITUDE + 0.01, 1.0)

# Include exact maximum altitude
ALTITUDES = np.append(
    ALTITUDES,
    MAX_ALTITUDE
)

ALTITUDES = np.unique(ALTITUDES)


# ==========================================================
# MARTIAN ATMOSPHERIC CONDITIONS
# ==========================================================

# Solar longitude: 0-360 degrees
SOLAR_LONGITUDES = np.arange(0, 360, 15)

# Local Martian solar time
LOCAL_TIMES = np.arange(0, 24, 3)

# Average climatological dust scenario
DUST_SCENARIO = 1

# High-resolution mode
HIGH_RESOLUTION = 1


# ==========================================================
# OUTPUT
# ==========================================================

OUTPUT_DIR = "data/raw/mcd"

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "MCD_Gale_Crater_Altitude_Data.csv"
)


# ==========================================================
# INITIALIZE MCD
# ==========================================================

mcd = mcd_class()

mcd.lat = LATITUDE
mcd.lon = LONGITUDE

mcd.zkey = 3

# zkey = 3 means altitude above local surface
mcd.hrkey = HIGH_RESOLUTION

mcd.dust = DUST_SCENARIO

# Request water-vapour volume mixing ratio.
# MCD variable 48 corresponds to vmr_h2o.
mcd.extvarkey[47] = 1


# ==========================================================
# EXTRACT ATMOSPHERIC DATA
# ==========================================================

records = []

total = (
    len(SOLAR_LONGITUDES)
    * len(LOCAL_TIMES)
    * len(ALTITUDES)
)

count = 0

print("\nStarting MCD atmospheric extraction...")
print("Location: Gale Crater")
print("Maximum altitude:", MAX_ALTITUDE, "m")
print("Total expected records:", total)


for ls in SOLAR_LONGITUDES:

    for local_time in LOCAL_TIMES:

        for altitude in ALTITUDES:

            count += 1

            try:

                mcd.xdate = float(ls)
                mcd.loct = float(local_time)

                # Height above local surface in metres
                mcd.xz = float(altitude)

                # Mars date is represented by solar longitude
                mcd.datekey = 1

                # Execute MCD calculation
                mcd.update()

                # Main atmospheric variables
                temperature = float(mcd.temp)
                pressure = float(mcd.pres)

                # MCD water-vapour volume mixing ratio
                water_vapor_vmr = float(
                    mcd.extvar[47]
                )

                # Reject invalid outputs
                if (
                    temperature <= 0
                    or pressure <= 0
                    or not np.isfinite(temperature)
                    or not np.isfinite(pressure)
                ):
                    continue

                if not np.isfinite(water_vapor_vmr):
                    water_vapor_vmr = np.nan

                records.append({

                    "latitude": LATITUDE,

                    "longitude": LONGITUDE,

                    "solar_longitude": ls,

                    "local_time": local_time,

                    "altitude_m": altitude,

                    "temperature_K": temperature,

                    "pressure_Pa": pressure,

                    "water_vapor_vmr_mol_mol":
                        water_vapor_vmr,

                    "data_source": "MCD_6.2"

                })

            except Exception as e:

                print(
                    f"Error at Ls={ls}, "
                    f"LT={local_time}, "
                    f"Altitude={altitude}: {e}"
                )

            if count % 100 == 0:

                print(
                    f"Processed {count}/{total}"
                )


# ==========================================================
# SAVE DATASET
# ==========================================================

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError(
        "No valid atmospheric records extracted. "
        "Check the MCD installation and data directory."
    )

df.to_csv(OUTPUT_FILE, index=False)

print("\n==========================================")
print("MCD EXTRACTION COMPLETED")
print("==========================================")

print("Total records:", len(df))

print("\nAltitude range:")
print(df["altitude_m"].min(),
      "to",
      df["altitude_m"].max())

print("\nTemperature range:")
print(df["temperature_K"].min(),
      "to",
      df["temperature_K"].max())

print("\nPressure range:")
print(df["pressure_Pa"].min(),
      "to",
      df["pressure_Pa"].max())

print("\nSaved dataset:")
print(OUTPUT_FILE)

print("\nFirst five records:")
print(df.head())

