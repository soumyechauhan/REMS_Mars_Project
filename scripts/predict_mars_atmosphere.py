import re
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime
from sklearn.ensemble import HistGradientBoostingRegressor


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path.home() / "REMS_Mars_Project"

DATASET_PATH = (
    PROJECT_DIR / "data/forecasting/REMS_Modeling_Dataset.csv"
)

SOLAR_LONGITUDE_PATH = (
    PROJECT_DIR / "MSL_Sol_Solar_Longitude.xlsx"
)

MODEL_DIR = PROJECT_DIR / "models/atmospheric"

TEMPERATURE_MODEL_PATH = (
    MODEL_DIR / "temperature_model.joblib"
)

PRESSURE_MODEL_PATH = (
    MODEL_DIR / "pressure_model.joblib"
)

PRESSURE_FALLBACK_PATH = (
    MODEL_DIR / "pressure_absolute_fallback.joblib"
)

PRESSURE_CHANGE_MODEL_PATH = (
    MODEL_DIR / "pressure_change_60min_model.joblib"
)

HUMIDITY_MODEL_PATH = (
    MODEL_DIR / "humidity_model_C.joblib"
)

OUTPUT_DIR = PROJECT_DIR / "results/predictions"


# ============================================================
# CONSTANTS
# ============================================================

MARS_SOL_SECONDS = 88775.244

BASE_FEATURES = [
    "sol",
    "local_solar_seconds",
    "time_sin",
    "time_cos",
    "solar_longitude",
    "season_sin",
    "season_cos",
]

HUMIDITY_FEATURES = BASE_FEATURES + [
    "ambient_temperature",
    "pressure",
    "humidity_sensor_temperature",
    "boom1_air_temperature",
    "boom2_air_temperature",
]


# ============================================================
# LMST PARSER
# ============================================================

def parse_lmst(value):

    value = str(value).strip()

    # Accept dataset format such as 03903M14:05:31.198.
    if "M" in value:
        value = value.split("M", 1)[1]

    match = re.fullmatch(
        r"(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)",
        value
    )

    if match:

        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3))

    else:

        match = re.fullmatch(
            r"(\d{1,2}):(\d{2})",
            value
        )

        if match:

            hours = int(match.group(1))
            minutes = int(match.group(2))
            seconds = 0.0

        else:

            match = re.fullmatch(
                r"(\d{1,2}):(\d{2})\.(\d+)",
                value
            )

            if not match:
                raise ValueError(
                    "Invalid LMST. Use HH:MM, HH:MM:SS "
                    "or HH:MM.sss."
                )

            hours = int(match.group(1))
            minutes = int(match.group(2))
            seconds = float("0." + match.group(3))

    if hours >= 24 or minutes >= 60 or seconds >= 60:
        raise ValueError("Invalid LMST value.")

    return hours * 3600 + minutes * 60 + seconds


# ============================================================
# LOAD ATMOSPHERIC DATASET
# ============================================================

def load_dataset():

    print("\nLoading atmospheric dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    df = pd.read_csv(DATASET_PATH)

    required = BASE_FEATURES + [
        "ambient_temperature",
        "pressure",
        "relative_humidity",
        "minute_id",
        "lmst",
        "timestamp",
        "humidity_sensor_temperature",
        "boom1_air_temperature",
        "boom2_air_temperature",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    numeric_columns = [
        "sol",
        "local_solar_seconds",
        "minute_id",
        "ambient_temperature",
        "pressure",
        "relative_humidity",
        "humidity_sensor_temperature",
        "boom1_air_temperature",
        "boom2_air_temperature",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(
        subset=[
            "sol",
            "local_solar_seconds",
            "minute_id"
        ]
    )

    df["sol"] = df["sol"].astype(int)
    df["minute_id"] = df["minute_id"].astype(int)

    print(f"Records: {len(df):,}")
    print(
        f"Dataset Sol range: "
        f"{df['sol'].min()} - {df['sol'].max()}"
    )

    return df


# ============================================================
# LOAD SOLAR LONGITUDE TABLE
# ============================================================

def load_solar_longitude_table():

    print("\nLoading solar longitude table...")

    if not SOLAR_LONGITUDE_PATH.exists():
        raise FileNotFoundError(
            f"Solar longitude file not found: "
            f"{SOLAR_LONGITUDE_PATH}"
        )

    excel = pd.ExcelFile(SOLAR_LONGITUDE_PATH)

    sheet = (
        "Time table"
        if "Time table" in excel.sheet_names
        else excel.sheet_names[0]
    )

    table = pd.read_excel(
        SOLAR_LONGITUDE_PATH,
        sheet_name=sheet
    )

    # Identify columns using their names.
    sol_column = None
    longitude_column = None

    for column in table.columns:

        name = re.sub(
            r"[^a-z0-9]+",
            " ",
            str(column).lower()
        ).strip()

        if (
            name in ["sol", "sol number", "mars sol",
                     "msl sol", "sol id"]
            or name.startswith("sol ")
        ):
            sol_column = column

        if (
            name == "ls"
            or "solar longitude" in name
            or name == "longitude"
        ):
            longitude_column = column

    # Fallback: search numerical columns.
    if sol_column is None:
        for column in table.columns:
            values = pd.to_numeric(
                table[column], errors="coerce"
            )

            if (
                values.notna().sum() > 10
                and values.min() >= 0
                and values.max() > 360
            ):
                sol_column = column
                break

    if longitude_column is None:
        for column in table.columns:
            values = pd.to_numeric(
                table[column], errors="coerce"
            )

            if (
                values.notna().sum() > 10
                and values.min() >= 0
                and values.max() <= 360
                and values.nunique() > 10
            ):
                if column != sol_column:
                    longitude_column = column
                    break

    if sol_column is None or longitude_column is None:

        raise ValueError(
            "Could not identify Sol and solar longitude "
            "columns in the Excel file.\n"
            f"Available columns: {list(table.columns)}"
        )

    table = table[[sol_column, longitude_column]].copy()

    table.columns = ["sol", "solar_longitude"]

    table["sol"] = pd.to_numeric(
        table["sol"], errors="coerce"
    )

    table["solar_longitude"] = pd.to_numeric(
        table["solar_longitude"], errors="coerce"
    )

    table = table.dropna()

    table = table[
        table["solar_longitude"].between(0, 360)
    ]

    table = (
        table.sort_values("sol")
        .drop_duplicates("sol")
        .reset_index(drop=True)
    )

    if len(table) < 2:
        raise ValueError(
            "Insufficient solar longitude records."
        )

    print(f"Solar longitude records: {len(table)}")
    print(
        f"Solar longitude Sol range: "
        f"{table['sol'].min()} - {table['sol'].max()}"
    )

    return table


# ============================================================
# SOLAR LONGITUDE FOR ANY SOL
# ============================================================

def get_solar_longitude(sol, solar_table):

    """
    Interpolates solar longitude when Sol is inside
    the Excel table range.

    Uses endpoint linear extrapolation outside that range.
    Extrapolated values must be treated cautiously.
    """

    sols = solar_table["sol"].to_numpy(dtype=float)

    longitude = solar_table[
        "solar_longitude"
    ].to_numpy(dtype=float)

    # Unwrap angular values to handle the 360 -> 0 transition.
    longitude_unwrapped = np.rad2deg(
        np.unwrap(np.deg2rad(longitude))
    )

    if sol < sols[0]:

        slope = (
            (longitude_unwrapped[1] - longitude_unwrapped[0])
            / (sols[1] - sols[0])
        )

        value = (
            longitude_unwrapped[0]
            + (sol - sols[0]) * slope
        )

        print(
            "\nWARNING: Requested Sol is earlier than "
            "the solar longitude table."
        )

    elif sol > sols[-1]:

        slope = (
            (longitude_unwrapped[-1] - longitude_unwrapped[-2])
            / (sols[-1] - sols[-2])
        )

        value = (
            longitude_unwrapped[-1]
            + (sol - sols[-1]) * slope
        )

        print(
            "\nWARNING: Requested Sol is later than "
            "the solar longitude table."
        )

        print(
            "Solar longitude is being extrapolated. "
            "Accuracy may be poor."
        )

    else:

        value = np.interp(
            sol,
            sols,
            longitude_unwrapped
        )

    return float(value % 360)


# ============================================================
# GENERATE MODEL FEATURES
# ============================================================

def generate_features(sol, lmst_seconds, solar_longitude):

    time_angle = (
        2 * np.pi * lmst_seconds / MARS_SOL_SECONDS
    )

    season_angle = np.deg2rad(solar_longitude)

    features = {
        "sol": sol,
        "local_solar_seconds": lmst_seconds,

        "time_sin": np.sin(time_angle),
        "time_cos": np.cos(time_angle),

        "solar_longitude": solar_longitude,

        "season_sin": np.sin(season_angle),
        "season_cos": np.cos(season_angle),
    }

    return pd.DataFrame(
        [features],
        columns=BASE_FEATURES
    )


# ============================================================
# LOAD TEMPERATURE MODEL
# ============================================================

def load_temperature_model():

    if not TEMPERATURE_MODEL_PATH.exists():
        raise FileNotFoundError(
            TEMPERATURE_MODEL_PATH
        )

    print("\nLoading temperature model...")

    model = joblib.load(
        TEMPERATURE_MODEL_PATH
    )

    print("Temperature model loaded.")

    return model


# ============================================================
# LOAD OR TRAIN ABSOLUTE PRESSURE MODEL
# ============================================================

def load_pressure_model(df):

    # First look for the previously trained model.
    if PRESSURE_MODEL_PATH.exists():

        print("\nLoading trained absolute pressure model...")

        model = joblib.load(
            PRESSURE_MODEL_PATH
        )

        print("Absolute pressure model loaded.")

        return model

    # Reuse the fallback if it was trained previously.
    if PRESSURE_FALLBACK_PATH.exists():

        print("\nLoading cached pressure fallback model...")

        return joblib.load(
            PRESSURE_FALLBACK_PATH
        )

    # Train a fallback absolute pressure model.
    print("\nAbsolute pressure model not found.")
    print("Training a fallback HistGradientBoosting model...")

    training_data = df.dropna(
        subset=BASE_FEATURES + ["pressure"]
    )

    X = training_data[BASE_FEATURES]
    y = training_data["pressure"]

    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=42
    )

    model.fit(X, y)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        PRESSURE_FALLBACK_PATH,
        compress=3
    )

    print("Fallback pressure model trained and saved.")
    print(
        "IMPORTANT: This fallback is a newly fitted model, "
        "not your previously evaluated pressure model."
    )

    return model


# ============================================================
# LOAD PRESSURE CHANGE MODEL
# ============================================================

def load_pressure_change_model():

    if not PRESSURE_CHANGE_MODEL_PATH.exists():
        raise FileNotFoundError(
            PRESSURE_CHANGE_MODEL_PATH
        )

    print("\nLoading 60-minute pressure change model...")

    model = joblib.load(
        PRESSURE_CHANGE_MODEL_PATH
    )

    return model


# ============================================================
# LOAD HUMIDITY MODEL
# ============================================================

def load_humidity_model():

    if not HUMIDITY_MODEL_PATH.exists():
        raise FileNotFoundError(
            HUMIDITY_MODEL_PATH
        )

    print("\nLoading humidity Model C...")

    model = joblib.load(
        HUMIDITY_MODEL_PATH
    )

    return model


# ============================================================
# FIND ACTUAL DATA, WHEN AVAILABLE
# ============================================================

def find_nearest_actual(df, sol, lmst_seconds):

    sol_data = df[df["sol"] == sol]

    if sol_data.empty:
        return None

    differences = abs(
        sol_data["local_solar_seconds"] - lmst_seconds
    )

    index = differences.idxmin()

    # Only treat an observation within 60 seconds
    # as a matching actual measurement.
    if differences.loc[index] > 60:
        return None

    return sol_data.loc[index]


# ============================================================
# MAKE PREDICTIONS
# ============================================================

def predict(
    base_input,
    temperature_model,
    pressure_model,
    pressure_change_model,
    humidity_model
):

    # --------------------------------------------------------
    # TEMPERATURE
    # --------------------------------------------------------

    predicted_temperature = float(
        temperature_model.predict(base_input)[0]
    )

    # --------------------------------------------------------
    # ABSOLUTE PRESSURE
    # --------------------------------------------------------

    predicted_pressure = float(
        pressure_model.predict(base_input)[0]
    )

    # --------------------------------------------------------
    # PRESSURE CHANGE OVER 60 MINUTES
    # --------------------------------------------------------

    predicted_pressure_change = float(
        pressure_change_model.predict(base_input)[0]
    )

    predicted_future_pressure = (
        predicted_pressure + predicted_pressure_change
    )

    # --------------------------------------------------------
    # HUMIDITY MODEL C
    # --------------------------------------------------------

    humidity_input = base_input.copy()

    humidity_input["ambient_temperature"] = (
        predicted_temperature
    )

    humidity_input["pressure"] = predicted_pressure

    # These measurements are unavailable for an unseen
    # Sol/time. Model C's trained imputer handles NaN values.
    humidity_input["humidity_sensor_temperature"] = np.nan
    humidity_input["boom1_air_temperature"] = np.nan
    humidity_input["boom2_air_temperature"] = np.nan

    humidity_input = humidity_input[
        HUMIDITY_FEATURES
    ]

    predicted_humidity = float(
        humidity_model.predict(humidity_input)[0]
    )

    # Keep RH within its physical percentage range.
    predicted_humidity = float(
        np.clip(predicted_humidity, 0, 100)
    )

    return {
        "predicted_temperature": predicted_temperature,
        "predicted_pressure": predicted_pressure,
        "predicted_pressure_change_60min": (
            predicted_pressure_change
        ),
        "predicted_future_pressure_60min": (
            predicted_future_pressure
        ),
        "predicted_humidity": predicted_humidity,
    }


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(
    sol,
    lmst,
    solar_longitude,
    result,
    actual
):

    print("\n")
    print("=" * 75)
    print("MARS ATMOSPHERIC PREDICTION")
    print("=" * 75)

    print(f"Sol: {sol}")
    print(f"Requested LMST: {lmst}")
    print(f"Solar Longitude: {solar_longitude:.5f} degrees")

    print("\nTEMPERATURE")
    print("-" * 75)

    print(
        f"Predicted Temperature: "
        f"{result['predicted_temperature']:.4f} K"
    )

    if actual is not None and pd.notna(
        actual["ambient_temperature"]
    ):

        print(
            f"Actual Temperature: "
            f"{actual['ambient_temperature']:.4f} K"
        )

    else:

        print("Actual Temperature: Not available")

    print("\nPRESSURE")
    print("-" * 75)

    print(
        f"Predicted Current Pressure: "
        f"{result['predicted_pressure']:.4f} Pa"
    )

    print(
        f"Predicted Pressure Change (60 min): "
        f"{result['predicted_pressure_change_60min']:.4f} Pa"
    )

    print(
        f"Predicted Pressure After 60 min: "
        f"{result['predicted_future_pressure_60min']:.4f} Pa"
    )

    if actual is not None and pd.notna(actual["pressure"]):

        print(
            f"Actual Pressure: "
            f"{actual['pressure']:.4f} Pa"
        )

    else:

        print("Actual Pressure: Not available")

    print("\nHUMIDITY")
    print("-" * 75)

    print(
        f"Predicted Relative Humidity: "
        f"{result['predicted_humidity']:.4f} %"
    )

    if actual is not None and pd.notna(
        actual["relative_humidity"]
    ):

        print(
            f"Actual Relative Humidity: "
            f"{actual['relative_humidity']:.4f} %"
        )

    else:

        print("Actual Relative Humidity: Not available")

    print("\nHUMIDITY INPUT INFORMATION")
    print("-" * 75)
    print("Sensor temperature: Median-imputed")
    print("Boom 1 air temperature: Median-imputed")
    print("Boom 2 air temperature: Median-imputed")

    print("=" * 75)


# ============================================================
# SAVE PREDICTION
# ============================================================

def save_prediction(
    sol,
    lmst,
    lmst_seconds,
    solar_longitude,
    result,
    actual
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_DIR / f"mars_prediction_sol_{sol}.csv"
    )

    record = {
        "sol": sol,
        "requested_lmst": lmst,
        "local_solar_seconds": lmst_seconds,
        "solar_longitude": solar_longitude,

        **result,

        "humidity_sensor_inputs": "median_imputed",

        "actual_temperature": np.nan,
        "actual_pressure": np.nan,
        "actual_humidity": np.nan,

        "prediction_created": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    if actual is not None:

        record["actual_temperature"] = (
            actual["ambient_temperature"]
        )

        record["actual_pressure"] = (
            actual["pressure"]
        )

        record["actual_humidity"] = (
            actual["relative_humidity"]
        )

    new_row = pd.DataFrame([record])

    if output_file.exists():

        previous = pd.read_csv(output_file)

        # Replace the same requested LMST if entered again.
        previous = previous[
            ~(
                previous["requested_lmst"].astype(str)
                == str(lmst)
            )
        ]

        combined = pd.concat(
            [previous, new_row],
            ignore_index=True
        )

    else:

        combined = new_row

    combined.to_csv(
        output_file,
        index=False
    )

    print("\nPREDICTION SAVED")
    print("-" * 75)
    print(f"File: {output_file}")
    print(f"Total predictions for Sol {sol}: {len(combined)}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("NASA MSL REMS - PREDICTION FOR UNAVAILABLE SOLS/TIMES")
    print("=" * 75)

    # Load data and solar longitude table.
    df = load_dataset()

    solar_table = load_solar_longitude_table()

    # Load models once.
    temperature_model = load_temperature_model()

    pressure_model = load_pressure_model(df)

    pressure_change_model = (
        load_pressure_change_model()
    )

    humidity_model = load_humidity_model()

    print("\nAll models loaded successfully.")

    print("\nEnter a Sol and LMST, even when that observation")
    print("does not exist in the atmospheric dataset.")

    print("\nType 'exit' to stop.")

    while True:

        print("\n" + "=" * 75)

        sol_text = input(
            "\nEnter Sol number (or exit): "
        ).strip()

        if sol_text.lower() in ["exit", "quit", "q"]:
            print("\nPrediction session ended.")
            break

        try:

            sol = int(sol_text)

            if sol < 0:
                raise ValueError(
                    "Sol number cannot be negative."
                )

            lmst = input(
                "Enter LMST (HH:MM, HH:MM:SS or HH:MM.sss): "
            ).strip()

            lmst_seconds = parse_lmst(lmst)

            # Obtain solar longitude even for an unavailable Sol.
            solar_longitude = get_solar_longitude(
                sol,
                solar_table
            )

            # Generate features without requiring an atmospheric
            # observation at the requested Sol/time.
            base_input = generate_features(
                sol,
                lmst_seconds,
                solar_longitude
            )

            # Predict atmospheric parameters.
            result = predict(
                base_input,
                temperature_model,
                pressure_model,
                pressure_change_model,
                humidity_model
            )

            # Actual values are only used for comparison.
            # They are not needed to generate the predictions.
            actual = find_nearest_actual(
                df,
                sol,
                lmst_seconds
            )

            display_results(
                sol,
                lmst,
                solar_longitude,
                result,
                actual
            )

            save_prediction(
                sol,
                lmst,
                lmst_seconds,
                solar_longitude,
                result,
                actual
            )

        except ValueError as error:

            print(f"\nINPUT ERROR: {error}")

        except Exception as error:

            print(f"\nPREDICTION ERROR: {error}")

            raise


if __name__ == "__main__":
    main()
