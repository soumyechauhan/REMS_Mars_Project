import re
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR / "data/forecasting/REMS_Modeling_Dataset.csv"
)

RESULT_DIR = BASE_DIR / "results/predictions"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# TIME CONVERSION
# ============================================================


def parse_lmst(lmst):

    """
    Supported formats:
    HH:MM
    HH:MM:SS
    HH:MM:SS.sss
    HH:MM.sss

    Examples:
    01:32
    01:32:56
    01:32:56.569
    01:32.569
    """

    lmst = lmst.strip()

    match = re.fullmatch(
        r"(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?",
        lmst
    )

    if match:

        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3) or 0)

    else:

        # Support HH:MM.sss, such as 01:32.569
        match = re.fullmatch(
            r"(\d{1,2}):(\d{2})\.(\d+)",
            lmst
        )

        if not match:
            raise ValueError(
                "Invalid time. Use HH:MM, HH:MM:SS, "
                "HH:MM:SS.sss or HH:MM.sss."
            )

        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float("0." + match.group(3))

    if hours >= 24 or minutes >= 60 or seconds >= 60:
        raise ValueError("Invalid LMST time.")

    return hours * 3600 + minutes * 60 + seconds

# ============================================================
# ERROR CALCULATION
# ============================================================

def calculate_percentage_error(actual, predicted):

    if pd.isna(actual) or pd.isna(predicted):
        return np.nan

    if actual == 0:
        return np.nan

    return abs(predicted - actual) / abs(actual) * 100


def calculate_signed_error(actual, predicted):

    if pd.isna(actual) or pd.isna(predicted):
        return np.nan

    if actual == 0:
        return np.nan

    return (predicted - actual) / abs(actual) * 100


# ============================================================
# FIND NEAREST OBSERVATION
# ============================================================

def find_nearest_observation(df, sol, requested_time):

    sol_data = df[df["sol"] == sol].copy()

    if sol_data.empty:
        raise ValueError(
            f"Sol {sol} is unavailable in the dataset."
        )

    requested_seconds = parse_lmst(requested_time)

    sol_data["time_difference"] = abs(
        sol_data["local_solar_seconds"] -
        requested_seconds
    )

    nearest = sol_data.loc[
        sol_data["time_difference"].idxmin()
    ]

    return nearest


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("NASA MARS REMS PREDICTION ERROR ANALYSIS")
    print("=" * 85)

    # --------------------------------------------------------
    # USER INPUT
    # --------------------------------------------------------

    sol = int(input("\nEnter Sol number: ").strip())

    requested_time = input(
        "Enter LMST (HH:MM or HH:MM:SS): "
    ).strip()

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    print("\nLoading REMS dataset...")

    df = pd.read_csv(DATASET_PATH)

    df["sol"] = pd.to_numeric(
        df["sol"], errors="coerce"
    )

    df = df.dropna(subset=["sol"]).copy()

    df["sol"] = df["sol"].astype(int)

    # --------------------------------------------------------
    # FIND NEAREST OBSERVATION
    # --------------------------------------------------------

    observation = find_nearest_observation(
        df,
        sol,
        requested_time
    )

    selected_time = observation["lmst"]

    time_difference = abs(
        observation["local_solar_seconds"] -
        parse_lmst(requested_time)
    )

    print("\nOBSERVATION DETAILS")
    print("-" * 85)

    print("Sol:", sol)
    print("Requested LMST:", requested_time)
    print("Selected REMS LMST:", selected_time)

    print(
        f"Time difference: {time_difference:.2f} seconds"
    )

    # --------------------------------------------------------
    # LOAD EXISTING PREDICTION
    # --------------------------------------------------------

    prediction_file = (
        RESULT_DIR / f"mars_prediction_sol_{sol}.csv"
    )

    if not prediction_file.exists():

        raise FileNotFoundError(
            f"\nPrediction file not found: {prediction_file}\n"
            "Run scripts/predict_mars_atmosphere.py first."
        )

    prediction_df = pd.read_csv(prediction_file)

    # Match the prediction to the selected observation.
    prediction_df["minute_id"] = pd.to_numeric(
        prediction_df["minute_id"], errors="coerce"
    )

    matching = prediction_df[
        prediction_df["minute_id"] == observation["minute_id"]
    ]

    if matching.empty:

        raise ValueError(
            "The saved prediction does not correspond to "
            "the selected Sol and time. Run the prediction "
            "script again for this requested time."
        )

    prediction = matching.iloc[0]

    # --------------------------------------------------------
    # TEMPERATURE
    # --------------------------------------------------------

    temp_actual = observation["ambient_temperature"]

    temp_predicted = prediction[
        "temperature_predicted_K"
    ]

    temp_absolute_error = (
        abs(temp_predicted - temp_actual)
        if pd.notna(temp_actual) and pd.notna(temp_predicted)
        else np.nan
    )

    temp_percentage_error = calculate_percentage_error(
        temp_actual,
        temp_predicted
    )

    temp_signed_error = calculate_signed_error(
        temp_actual,
        temp_predicted
    )

    # --------------------------------------------------------
    # PRESSURE
    # Compare future predicted and actual pressure.
    # --------------------------------------------------------

    future_minute_id = int(observation["minute_id"]) + 60

    future_observation = df[
        (df["sol"] == sol) &
        (df["minute_id"] == future_minute_id)
    ]

    pressure_actual = np.nan

    if not future_observation.empty:

        pressure_actual = future_observation.iloc[0]["pressure"]

    pressure_predicted = prediction[
        "pressure_future_predicted_Pa"
    ]

    pressure_absolute_error = (
        abs(pressure_predicted - pressure_actual)
        if pd.notna(pressure_actual) and pd.notna(pressure_predicted)
        else np.nan
    )

    pressure_percentage_error = calculate_percentage_error(
        pressure_actual,
        pressure_predicted
    )

    pressure_signed_error = calculate_signed_error(
        pressure_actual,
        pressure_predicted
    )

    # --------------------------------------------------------
    # HUMIDITY
    # --------------------------------------------------------

    humidity_actual = observation["relative_humidity"]

    humidity_predicted = prediction[
        "humidity_predicted_percent"
    ]

    humidity_absolute_error = (
        abs(humidity_predicted - humidity_actual)
        if pd.notna(humidity_actual) and pd.notna(humidity_predicted)
        else np.nan
    )

    humidity_percentage_error = calculate_percentage_error(
        humidity_actual,
        humidity_predicted
    )

    humidity_signed_error = calculate_signed_error(
        humidity_actual,
        humidity_predicted
    )

    # ========================================================
    # COMPARISON TABLE
    # ========================================================

    results = pd.DataFrame({

        "Parameter": [
            "Temperature",
            "Pressure (60-minute future)",
            "Relative Humidity"
        ],

        "Unit": [
            "K",
            "Pa",
            "%"
        ],

        "Actual": [
            temp_actual,
            pressure_actual,
            humidity_actual
        ],

        "Predicted": [
            temp_predicted,
            pressure_predicted,
            humidity_predicted
        ],

        "Absolute_Error": [
            temp_absolute_error,
            pressure_absolute_error,
            humidity_absolute_error
        ],

        "Percentage_Error": [
            temp_percentage_error,
            pressure_percentage_error,
            humidity_percentage_error
        ],

        "Signed_Error_Percentage": [
            temp_signed_error,
            pressure_signed_error,
            humidity_signed_error
        ]

    })

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\n" + "=" * 100)
    print("ACTUAL VS PREDICTED ATMOSPHERIC PARAMETERS")
    print("=" * 100)

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 100)
    print("PERCENTAGE ERROR SUMMARY")
    print("=" * 100)

    for _, row in results.iterrows():

        error = row["Percentage_Error"]

        if pd.isna(error):

            print(
                f"{row['Parameter']}: Actual or predicted value unavailable."
            )

        else:

            print(
                f"{row['Parameter']}: {error:.4f}%"
            )

    # ========================================================
    # SAVE OUTPUT
    # ========================================================

    output_file = (
        RESULT_DIR /
        f"mars_prediction_error_sol_{sol}_"
        f"minute_{int(observation['minute_id'])}.csv"
    )

    results.insert(0, "sol", sol)

    results.insert(1, "requested_lmst", requested_time)

    results.insert(2, "selected_lmst", selected_time)

    results.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 100)
    print("ERROR ANALYSIS COMPLETED")
    print("=" * 100)

    print("\nResults saved to:")
    print(output_file)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nOperation cancelled.")

    except Exception as error:
        print("\nERROR:", error)
        raise
