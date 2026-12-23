import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime
import re
import sys


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "forecasting" / "models"

MODEL_DIR = BASE_DIR / "models" / "random_forest"

OUTPUT_DIR = BASE_DIR / "results" / "interactive_predictions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. DATASET AND MODEL CONFIGURATION
# ============================================================

CONFIG = {
    "Temperature": {
        "dataset": DATA_DIR / "ambient_temperature_forecast_60min.csv",
        "model": MODEL_DIR / "ambient_temperature_random_forest.joblib",
        "unit": "K",
    },

    "Pressure": {
        "dataset": DATA_DIR / "pressure_forecast_60min.csv",
        "model": MODEL_DIR / "pressure_random_forest.joblib",
        "unit": "Pa",
    },

    "Humidity": {
        "dataset": DATA_DIR / "relative_humidity_forecast_60min.csv",
        "model": MODEL_DIR / "relative_humidity_random_forest.joblib",
        "unit": "%",
    },
}


# ============================================================
# 3. LOAD TRAINED MODELS
# ============================================================

def load_trained_models():

    models = {}

    print("\nLoading trained Random Forest models...")

    for name, config in CONFIG.items():

        model_path = config["model"]

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        artifact = joblib.load(model_path)

        if isinstance(artifact, dict):

            model = artifact["model"]

            feature_columns = artifact.get(
                "feature_columns"
            )

            if feature_columns is None:
                raise ValueError(
                    f"Feature columns missing in {model_path}"
                )

            artifact_target = artifact.get("target")

        else:

            model = artifact

            feature_columns = getattr(
                model,
                "feature_names_in_",
                None
            )

            artifact_target = None

            if feature_columns is None:
                raise ValueError(
                    f"Cannot identify features in {model_path}"
                )

        models[name] = {
            "model": model,
            "features": list(feature_columns),
            "target": artifact_target,
        }

        print(f"{name}: Model loaded successfully")

        if artifact_target:
            print(f"  Model target: {artifact_target}")

    return models


# ============================================================
# 4. LOAD FORECAST DATASETS
# ============================================================

def load_forecast_datasets():

    datasets = {}

    print("\nLoading forecast datasets...")

    for name, config in CONFIG.items():

        path = config["dataset"]

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        df = pd.read_csv(path)

        required_columns = [
            "sol",
            "forecast_origin_timestamp",
            "target_timestamp",
            "local_solar_hour",
            "local_solar_minute",
            "target",
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name} dataset is missing columns: {missing}"
            )

        # Sol numbers
        df["sol"] = pd.to_numeric(
            df["sol"],
            errors="coerce"
        )

        # IMPORTANT:
        # These timestamps are seconds, not nanoseconds.
        # Keep them numeric for matching and horizon checking.

        df["_origin_seconds"] = pd.to_numeric(
            df["forecast_origin_timestamp"],
            errors="coerce"
        )

        df["_target_seconds"] = pd.to_numeric(
            df["target_timestamp"],
            errors="coerce"
        )

        df["local_solar_hour"] = pd.to_numeric(
            df["local_solar_hour"],
            errors="coerce"
        )

        df["local_solar_minute"] = pd.to_numeric(
            df["local_solar_minute"],
            errors="coerce"
        )

        df["target"] = pd.to_numeric(
            df["target"],
            errors="coerce"
        )

        df = df.dropna(
            subset=[
                "sol",
                "_origin_seconds",
                "_target_seconds",
                "local_solar_hour",
                "local_solar_minute",
                "target",
            ]
        )

        datasets[name] = df

        print(
            f"{name}: {len(df):,} records loaded"
        )

    return datasets


# ============================================================
# 5. FIND COMMON MEASUREMENT TIME
# ============================================================

def find_common_origin(
    datasets,
    requested_sol,
    requested_hour,
    requested_minute
):

    timestamp_sets = {}

    for name, df in datasets.items():

        sol_data = df[
            df["sol"].round() == requested_sol
        ]

        if sol_data.empty:
            raise ValueError(
                f"No data available for Sol {requested_sol} "
                f"in {name} dataset."
            )

        timestamp_sets[name] = set(
            sol_data["_origin_seconds"].round().astype("int64")
        )

    common_timestamps = set.intersection(
        *timestamp_sets.values()
    )

    if not common_timestamps:
        raise ValueError(
            f"No common measurement time exists for Sol {requested_sol}."
        )

    # Use pressure dataset as the reference for local solar time.

    reference = datasets["Pressure"]

    candidates = reference[
        (reference["sol"].round() == requested_sol)
        &
        (
            reference["_origin_seconds"].round().astype("int64")
            .isin(common_timestamps)
        )
    ].copy()

    candidates["_time_seconds"] = (
        candidates["local_solar_hour"] * 3600
        +
        candidates["local_solar_minute"] * 60
    )

    requested_seconds = (
        requested_hour * 3600
        +
        requested_minute * 60
    )

    difference = abs(
        candidates["_time_seconds"] - requested_seconds
    )

    # Handle times close to midnight correctly.

    candidates["_time_difference"] = np.minimum(
        difference,
        86400 - difference
    )

    selected = candidates.sort_values(
        "_time_difference"
    ).iloc[0]

    origin_seconds = int(
        round(selected["_origin_seconds"])
    )

    selected_hour = int(
        selected["local_solar_hour"]
    )

    selected_minute = int(
        selected["local_solar_minute"]
    )

    time_difference = float(
        selected["_time_difference"]
    )

    return (
        origin_seconds,
        selected_hour,
        selected_minute,
        time_difference
    )


# ============================================================
# 6. GET MATCHING ROW FOR EACH PARAMETER
# ============================================================

def get_matching_rows(
    datasets,
    requested_sol,
    origin_seconds
):

    selected_rows = {}

    for name, df in datasets.items():

        matching = df[
            (df["sol"].round() == requested_sol)
            &
            (
                df["_origin_seconds"].round().astype("int64")
                == origin_seconds
            )
        ]

        if matching.empty:
            raise ValueError(
                f"No matching forecast row for {name}."
            )

        if len(matching) > 1:
            raise ValueError(
                f"Multiple matching rows found for {name} "
                f"at timestamp {origin_seconds}."
            )

        selected_rows[name] = matching.iloc[0]

    return selected_rows


# ============================================================
# 7. VERIFY 60-MINUTE FORECAST HORIZON
# ============================================================

def verify_forecast_horizon(selected_rows):

    print("\nVERIFYING FORECAST HORIZON")
    print("=" * 65)

    for name, row in selected_rows.items():

        origin = float(row["_origin_seconds"])

        target = float(row["_target_seconds"])

        difference = target - origin

        if not np.isclose(difference, 3600, atol=1):
            raise ValueError(
                f"{name}: Expected 60 minutes, "
                f"but found {difference / 60:.4f} minutes."
            )

        print(
            f"{name}: 60-minute forecast verified"
        )


# ============================================================
# 8. PREPARE INPUT FEATURES
# ============================================================

def prepare_features(row, feature_columns, name):

    missing_features = [
        col for col in feature_columns
        if col not in row.index
    ]

    if missing_features:
        raise ValueError(
            f"{name} is missing model features:\n"
            f"{missing_features}"
        )

    X = pd.DataFrame(
        [
            {
                col: row[col]
                for col in feature_columns
            }
        ],
        columns=feature_columns
    )

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError(
            f"{name}: Infinite values found in model inputs."
        )

    # The trained model pipeline handles preprocessing
    # according to the preprocessing used during training.

    return X


# ============================================================
# 9. MAKE PREDICTIONS
# ============================================================

def make_predictions(
    selected_rows,
    trained_models
):

    results = []

    print("\nRUNNING TRAINED RANDOM FOREST MODELS")
    print("=" * 65)

    for name in CONFIG:

        row = selected_rows[name]

        model_info = trained_models[name]

        model = model_info["model"]

        feature_columns = model_info["features"]

        # Prepare features
        X = prepare_features(
            row,
            feature_columns,
            name
        )

        # Predict future value
        prediction = float(
            model.predict(X)[0]
        )

        # Actual future measurement
        actual = float(row["target"])

        # Calculate errors
        signed_error = prediction - actual

        absolute_error = abs(signed_error)

        # Percentage error, when actual is nonzero
        if actual != 0:
            percentage_error = (
                absolute_error / abs(actual)
            ) * 100
        else:
            percentage_error = np.nan

        target_seconds = int(
            round(row["_target_seconds"])
        )

        result = {
            "Parameter": name,
            "Predicted": prediction,
            "Actual": actual,
            "Signed_Error": signed_error,
            "Absolute_Error": absolute_error,
            "Percentage_Error": percentage_error,
            "Unit": CONFIG[name]["unit"],
            "Target_Timestamp": target_seconds,
        }

        results.append(result)

        print(f"\n{name}")

        print(
            f"Predicted: {prediction:.4f} "
            f"{CONFIG[name]['unit']}"
        )

        print(
            f"Actual: {actual:.4f} "
            f"{CONFIG[name]['unit']}"
        )

        print(
            f"Absolute Error: {absolute_error:.4f} "
            f"{CONFIG[name]['unit']}"
        )

        print(
            f"Percentage Error: {percentage_error:.4f}%"
            if np.isfinite(percentage_error)
            else "Percentage Error: Not defined"
        )

    return pd.DataFrame(results)


# ============================================================
# 10. DISPLAY FINAL RESULTS
# ============================================================

def display_results(
    results_df,
    sol,
    selected_hour,
    selected_minute,
    time_difference
):

    print("\n")
    print("=" * 80)
    print("             NASA MSL REMS - FINAL PREDICTIONS")
    print("=" * 80)

    print(f"\nSol: {sol}")

    print(
        f"Requested local solar time: "
        f"{selected_hour:02d}:{selected_minute:02d}"
    )

    print(
        f"Nearest measurement difference: "
        f"{time_difference / 60:.2f} minutes"
    )

    print(
        f"Forecast horizon: 60 minutes"
    )

    print("\nRESULTS")
    print("-" * 80)

    for _, row in results_df.iterrows():

        print(f"\n{row['Parameter']}")

        print(
            f"Predicted: {row['Predicted']:.4f} {row['Unit']}"
        )

        print(
            f"Actual: {row['Actual']:.4f} {row['Unit']}"
        )

        print(
            f"Signed Error: {row['Signed_Error']:.4f}"
        )

        print(
            f"Absolute Error: {row['Absolute_Error']:.4f}"
        )

        print(
            f"Percentage Error: {row['Percentage_Error']:.4f}%"
            if np.isfinite(row["Percentage_Error"])
            else "Percentage Error: Not defined"
        )

    print("\n")
    print("=" * 80)
    print("                    ERROR SUMMARY")
    print("=" * 80)

    display_columns = [
        "Parameter",
        "Predicted",
        "Actual",
        "Signed_Error",
        "Absolute_Error",
        "Percentage_Error",
        "Unit",
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )


# ============================================================
# 11. SAVE RESULTS
# ============================================================

def save_results(
    results_df,
    sol,
    requested_hour,
    requested_minute,
    selected_hour,
    selected_minute
):

    results_df = results_df.copy()

    results_df.insert(0, "Sol", sol)

    results_df.insert(
        1,
        "Requested_Local_Solar_Time",
        f"{requested_hour:02d}:{requested_minute:02d}"
    )

    results_df.insert(
        2,
        "Selected_Local_Solar_Time",
        f"{selected_hour:02d}:{selected_minute:02d}"
    )

    filename = (
        f"prediction_sol_{sol}_"
        f"{selected_hour:02d}{selected_minute:02d}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    output_path = OUTPUT_DIR / filename

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\nResults saved successfully.")

    print(f"File: {output_path}")


# ============================================================
# 12. MAIN PROGRAM
# ============================================================

def main():

    print("\n")
    print("=" * 80)
    print("       NASA MSL REMS - INTERACTIVE PREDICTION SYSTEM")
    print("=" * 80)

    print("\nPredicting Mars environmental conditions 60 minutes ahead.")

    print("\nParameters:")
    print("1. Ambient Temperature")
    print("2. Atmospheric Pressure")
    print("3. Relative Humidity")

    print("\n" + "-" * 80)

    # --------------------------------------------------------
    # USER INPUT: SOL
    # --------------------------------------------------------

    while True:

        try:

            sol = int(
                input("\nEnter Sol number: ").strip()
            )

            if sol < 0:
                print("Sol cannot be negative.")
                continue

            break

        except ValueError:
            print("Please enter a valid integer Sol number.")

    # --------------------------------------------------------
    # USER INPUT: LOCAL SOLAR TIME
    # --------------------------------------------------------

    while True:

        time_input = input(
            "Enter local solar time (HH:MM): "
        ).strip()

        if re.fullmatch(
            r"\d{1,2}:\d{2}",
            time_input
        ):

            hour, minute = map(
                int,
                time_input.split(":")
            )

            if 0 <= hour <= 23 and 0 <= minute <= 59:
                break

        print(
            "Invalid time. Enter a time such as 14:30."
        )

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    trained_models = load_trained_models()

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    datasets = load_forecast_datasets()

    # --------------------------------------------------------
    # FIND NEAREST COMMON TIME
    # --------------------------------------------------------

    print("\nFinding nearest common measurement...")

    (
        origin_seconds,
        selected_hour,
        selected_minute,
        time_difference
    ) = find_common_origin(
        datasets,
        sol,
        hour,
        minute
    )

    print("\nSelected measurement:")

    print(f"Sol: {sol}")

    print(
        f"Local solar time: "
        f"{selected_hour:02d}:{selected_minute:02d}"
    )

    print(
        f"Origin timestamp: {origin_seconds}"
    )

    # --------------------------------------------------------
    # GET MATCHING ROWS
    # --------------------------------------------------------

    selected_rows = get_matching_rows(
        datasets,
        sol,
        origin_seconds
    )

    # --------------------------------------------------------
    # VERIFY 60-MINUTE HORIZON
    # --------------------------------------------------------

    verify_forecast_horizon(
        selected_rows
    )

    # --------------------------------------------------------
    # PREDICT ALL THREE PARAMETERS
    # --------------------------------------------------------

    results_df = make_predictions(
        selected_rows,
        trained_models
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    display_results(
        results_df,
        sol,
        selected_hour,
        selected_minute,
        time_difference
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    save_results(
        results_df,
        sol,
        hour,
        minute,
        selected_hour,
        selected_minute
    )

    print("\nPrediction process completed successfully.")


# ============================================================
# 13. EXECUTION
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\nPrediction cancelled by user.")
        sys.exit(0)

    except Exception as error:

        print("\n" + "=" * 80)
        print("ERROR")
        print("=" * 80)

        print(error)

        sys.exit(1)

