import numpy as np
import pandas as pd
import joblib

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = Path("data/forecasting/REMS_Minute_Refined.csv")

MODEL_FILES = {
    "temperature": Path(
        "models/random_forest/ambient_temperature_random_forest.joblib"
    ),
    "pressure": Path(
        "models/random_forest/pressure_change_random_forest.joblib"
    ),
    "humidity": Path(
        "models/random_forest/relative_humidity_random_forest.joblib"
    )
}

SENSORS = [
    "ambient_temperature",
    "pressure",
    "relative_humidity",
    "humidity_sensor_temperature",
    "boom1_air_temperature",
    "boom2_air_temperature"
]

LAGS = [0, 1, 5]

FORECAST_HORIZON = 60

OUTPUT_DIR = Path("results/interactive_predictions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

def load_models():

    models = {}

    for name, path in MODEL_FILES.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}"
            )

        obj = joblib.load(path)

        if obj["forecast_horizon_minutes"] != FORECAST_HORIZON:
            raise ValueError(
                f"{name} model is not a "
                f"{FORECAST_HORIZON}-minute model."
            )

        models[name] = obj

    return models


# ============================================================
# BUILD MODEL FEATURES
# ============================================================

def build_features(df, origin, feature_columns):

    features = {}

    hour = int(origin["local_solar_hour"])
    minute = int(origin["local_solar_minute"])

    solar_minutes = hour * 60 + minute

    # Solar-time features used during model training.
    features["local_solar_hour"] = hour
    features["local_solar_minute"] = minute

    features["solar_time_sin"] = np.sin(
        2 * np.pi * solar_minutes / 1440
    )

    features["solar_time_cos"] = np.cos(
        2 * np.pi * solar_minutes / 1440
    )

    sol = int(origin["sol"])
    minute_id = int(origin["minute_id"])

    # Reproduce the exact historical lag matching.
    for lag in LAGS:

        historical = df[
            (df["sol"] == sol) &
            (df["minute_id"] == minute_id - lag)
        ]

        if historical.empty:
            historical_row = None
        else:
            historical_row = historical.iloc[0]

        for sensor in SENSORS:

            value_col = f"{sensor}_refined"
            missing_col = f"{sensor}_missing"
            imputed_col = f"{sensor}_imputed"

            if historical_row is None:

                features[f"{sensor}_lag_{lag}"] = np.nan

                features[
                    f"{sensor}_missing_lag_{lag}"
                ] = np.nan

                features[
                    f"{sensor}_imputed_lag_{lag}"
                ] = np.nan

            else:

                features[f"{sensor}_lag_{lag}"] = (
                    historical_row[value_col]
                )

                features[
                    f"{sensor}_missing_lag_{lag}"
                ] = historical_row[missing_col]

                features[
                    f"{sensor}_imputed_lag_{lag}"
                ] = historical_row[imputed_col]

    X = pd.DataFrame([features])

    # Preserve the exact feature names and order saved with the model.
    X = X.reindex(columns=feature_columns)

    return X


# ============================================================
# FIND VALID FORECAST ORIGINS
# ============================================================

def find_nearest_valid_origin(df, sol, hour, minute):

    sol_data = df[
        (df["sol"] == sol) &
        (df["mixed_sol_minute"] == 0)
    ].copy()

    if sol_data.empty:
        raise ValueError(
            "No valid measurements are available for this Sol."
        )

    # All available, unmixed minute IDs in this Sol.
    available_ids = set(
        sol_data["minute_id"].astype(int)
    )

    # A forecast origin is valid only when an exact measurement
    # exists 60 minutes later in the same Sol.
    candidates = sol_data[
        sol_data["minute_id"].astype(int).apply(
            lambda x: x + FORECAST_HORIZON in available_ids
        )
    ].copy()

    if candidates.empty:
        raise ValueError(
            "No valid forecast origin has an actual measurement "
            "exactly 60 minutes later for this Sol."
        )

    requested_seconds = hour * 3600 + minute * 60

    candidates["time_difference"] = (
        candidates["local_solar_seconds"] -
        requested_seconds
    ).abs()

    # Find the nearest valid forecast origin.
    origin = candidates.loc[
        candidates["time_difference"].idxmin()
    ]

    time_difference = float(
        origin["time_difference"]
    )

    return origin, time_difference


# ============================================================
# FIND ACTUAL MEASUREMENT
# ============================================================

def find_actual_target(df, sol, minute_id):

    target_id = minute_id + FORECAST_HORIZON

    target_rows = df[
        (df["sol"] == sol) &
        (df["minute_id"] == target_id) &
        (df["mixed_sol_minute"] == 0)
    ]

    if target_rows.empty:
        raise ValueError(
            "Actual measurement exactly 60 minutes later "
            "is unavailable."
        )

    return target_rows.iloc[0]


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\n" + "=" * 75)
    print("              MARS ENVIRONMENTAL FORECASTING SYSTEM")
    print("=" * 75)

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    print("\nLoading REMS dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    df["sol"] = pd.to_numeric(
        df["sol"], errors="raise"
    )

    df["minute_id"] = pd.to_numeric(
        df["minute_id"], errors="raise"
    )

    df = df.sort_values(
        ["sol", "minute_id"]
    ).reset_index(drop=True)

    if df.duplicated(["sol", "minute_id"]).any():
        raise ValueError(
            "Duplicate Sol/minute_id combinations found."
        )

    print("Dataset loaded:", f"{len(df):,}", "records")

    print(
        "Available Sols:",
        int(df["sol"].min()),
        "-",
        int(df["sol"].max())
    )

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    print("\nLoading trained Random Forest models...")

    models = load_models()

    print("Temperature model: Loaded")
    print("Pressure model: Loaded")
    print("Humidity model: Loaded")

    # --------------------------------------------------------
    # USER INPUT
    # --------------------------------------------------------

    print("\n" + "-" * 75)
    print("ENTER FORECAST INPUT")
    print("-" * 75)

    sol = int(input("\nEnter Martian Sol: "))

    hour = int(
        input("Enter local solar hour (0-23): ")
    )

    minute = int(
        input("Enter local solar minute (0-59): ")
    )

    if not (0 <= hour <= 23):
        raise ValueError(
            "Invalid hour. Enter a value between 0 and 23."
        )

    if not (0 <= minute <= 59):
        raise ValueError(
            "Invalid minute. Enter a value between 0 and 59."
        )

    if sol not in set(df["sol"].unique()):
        raise ValueError(
            "This Sol is not available in the dataset."
        )

    # --------------------------------------------------------
    # FIND NEAREST VALID FORECAST ORIGIN
    # --------------------------------------------------------

    origin, time_difference = find_nearest_valid_origin(
        df,
        sol,
        hour,
        minute
    )

    selected_hour = int(
        origin["local_solar_hour"]
    )

    selected_minute = int(
        origin["local_solar_minute"]
    )

    print("\n" + "=" * 75)
    print("                 SELECTED FORECAST ORIGIN")
    print("=" * 75)

    print("Sol:", sol)

    print(
        "Requested local time:",
        f"{hour:02d}:{minute:02d}"
    )

    print(
        "Selected local time:",
        f"{selected_hour:02d}:{selected_minute:02d}"
    )

    print(
        "Time difference:",
        f"{time_difference:.2f} seconds",
        f"({time_difference / 60:.2f} minutes)"
    )

    print(
        "Origin minute ID:",
        int(origin["minute_id"])
    )

    print(
        "Forecast target time:",
        f"approximately {FORECAST_HORIZON} minutes "
        "after the selected origin"
    )

    if time_difference > 300:
        print(
            "\nWARNING: The selected measurement is more than "
            "5 minutes away from your requested time."
        )

    confirmation = input(
        "\nUse this forecast origin? (y/n): "
    ).strip().lower()

    if confirmation != "y":
        print("\nPrediction cancelled.")
        return

    # --------------------------------------------------------
    # FIND EXACT TARGET
    # --------------------------------------------------------

    minute_id = int(origin["minute_id"])

    actual_row = find_actual_target(
        df,
        sol,
        minute_id
    )

    print("\nForecast horizon:", FORECAST_HORIZON, "minutes")

    print(
        "Origin timestamp:",
        int(origin["timestamp"])
    )

    print(
        "Target timestamp:",
        int(actual_row["timestamp"])
    )

    # --------------------------------------------------------
    # PREDICT ALL THREE PARAMETERS
    # --------------------------------------------------------

    predictions = {}

    print("\nGenerating predictions...")

    for name, obj in models.items():

        feature_columns = obj["feature_columns"]

        X = build_features(
            df,
            origin,
            feature_columns
        )

        prediction = float(
            obj["model"].predict(X)[0]
        )

        # Pressure model predicts pressure change.
        # Reconstruct absolute pressure using origin pressure.
        if name == "pressure":

            current_pressure = origin[
                "pressure_refined"
            ]

            if pd.isna(current_pressure):
                raise ValueError(
                    "Current pressure is unavailable. "
                    "Cannot reconstruct pressure prediction."
                )

            prediction = float(
                current_pressure + prediction
            )

        predictions[name] = prediction

    # --------------------------------------------------------
    # GET ACTUAL MEASUREMENTS
    # --------------------------------------------------------

    # Actual values always come from original measurements.
    # Imputed/refined values are not used as actual targets.

    actuals = {
        "temperature": actual_row["ambient_temperature"],
        "pressure": actual_row["pressure"],
        "humidity": actual_row["relative_humidity"]
    }

    labels = {
        "temperature": "Ambient Temperature",
        "pressure": "Atmospheric Pressure",
        "humidity": "Relative Humidity"
    }

    units = {
        "temperature": "K",
        "pressure": "dataset units",
        "humidity": "dataset units"
    }

    # --------------------------------------------------------
    # CALCULATE INDIVIDUAL ERRORS
    # --------------------------------------------------------

    results = []

    print("\n" + "=" * 100)
    print("                         FORECASTING RESULTS")
    print("=" * 100)

    print(
        f"{'Parameter':<25}"
        f"{'Predicted':>15}"
        f"{'Actual':>15}"
        f"{'Abs Error':>15}"
        f"{'Error %':>15}"
    )

    print("-" * 100)

    for name in [
        "temperature",
        "pressure",
        "humidity"
    ]:

        predicted = predictions[name]
        actual = actuals[name]

        if pd.isna(actual):

            actual_value = np.nan
            absolute_error = np.nan
            percentage_error = np.nan

            actual_display = "Unavailable"
            error_display = "N/A"
            percentage_display = "N/A"

        else:

            actual_value = float(actual)

            absolute_error = abs(
                predicted - actual_value
            )

            percentage_error = (
                absolute_error / abs(actual_value) * 100
                if actual_value != 0
                else np.nan
            )

            actual_display = f"{actual_value:.6f}"
            error_display = f"{absolute_error:.6f}"

            percentage_display = (
                f"{percentage_error:.2f}%"
                if pd.notna(percentage_error)
                else "N/A"
            )

        print(
            f"{labels[name]:<25}"
            f"{predicted:>15.6f}"
            f"{actual_display:>15}"
            f"{error_display:>15}"
            f"{percentage_display:>15}"
        )

        results.append({

            "sol": sol,

            "requested_hour": hour,
            "requested_minute": minute,

            "selected_origin_hour": selected_hour,
            "selected_origin_minute": selected_minute,

            "time_difference_seconds": time_difference,

            "origin_minute_id": minute_id,
            "target_minute_id": minute_id + FORECAST_HORIZON,

            "origin_timestamp": int(origin["timestamp"]),
            "target_timestamp": int(actual_row["timestamp"]),

            "forecast_horizon_minutes": FORECAST_HORIZON,

            "parameter": labels[name],
            "unit": units[name],

            "predicted": predicted,
            "actual": actual_value,

            "absolute_error": absolute_error,
            "percentage_error": percentage_error

        })

    print("=" * 100)

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    result_df = pd.DataFrame(results)

    output_file = OUTPUT_DIR / (
        f"sol_{sol}_{hour:02d}_{minute:02d}.csv"
    )

    result_df.to_csv(
        output_file,
        index=False
    )

    print("\nResults saved to:")
    print(output_file)

    # --------------------------------------------------------
    # INDIVIDUAL ERROR SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("                    INDIVIDUAL ERROR SUMMARY")
    print("=" * 75)

    for _, row in result_df.iterrows():

        print(f"\n{row['parameter']}:")

        if pd.isna(row["actual"]):

            print("Actual measurement unavailable.")

        else:

            print(
                f"Absolute error: {row['absolute_error']:.6f} "
                f"{row['unit']}"
            )

            if pd.notna(row["percentage_error"]):

                print(
                    f"Percentage error: "
                    f"{row['percentage_error']:.2f}%"
                )

    print("\n" + "=" * 75)
    print("Prediction completed successfully.")
    print("=" * 75)


if __name__ == "__main__":

    try:
        main()

    except (ValueError, FileNotFoundError, KeyError) as error:

        print("\nERROR:", error)

    except KeyboardInterrupt:

        print("\nPrediction cancelled by user.")
