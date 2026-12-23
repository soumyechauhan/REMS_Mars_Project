from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==================================================
# CONFIGURATION
# ==================================================

INPUT_FILE = Path("data/forecasting/REMS_Minute_Seasonal.csv")

MODEL_DIR = Path("models/seasonal_time/pressure_change")
RESULT_DIR = Path("results/seasonal_time/pressure_change")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = 60

TRAIN_RANGE = (3903, 4109)
VAL_RANGE = (4110, 4154)
TEST_RANGE = (4155, 4199)


# ==================================================
# LOAD DATA
# ==================================================

print("Loading REMS seasonal dataset...")

df = pd.read_csv(INPUT_FILE)

df = df[df["mixed_sol_minute"] == False].copy()

df["minute_id"] = pd.to_numeric(
    df["minute_id"], errors="coerce"
)

df["pressure"] = pd.to_numeric(
    df["pressure"], errors="coerce"
)

df = df.dropna(
    subset=[
        "sol",
        "minute_id",
        "pressure",
        "local_solar_seconds",
        "solar_longitude"
    ]
).copy()

df["sol"] = df["sol"].astype(int)
df["minute_id"] = df["minute_id"].astype(int)

# Ensure each Sol/minute has a unique observation.
if df.duplicated(["sol", "minute_id"]).any():
    raise ValueError("Duplicate Sol/minute_id records found.")

print("Available actual pressure measurements:", len(df))
print("Available Sols:", df["sol"].nunique())


# ==================================================
# CREATE 60-MINUTE PRESSURE CHANGE TARGET
# ==================================================

print("\nCreating 60-minute pressure-change targets...")

# Each starting observation is matched with the actual
# pressure measurement exactly 60 minutes later.
origin = df[
    [
        "sol",
        "minute_id",
        "pressure",
        "local_solar_seconds",
        "solar_longitude",
        "mars_season"
    ]
].copy()

future = df[
    ["sol", "minute_id", "pressure"]
].copy()

future["minute_id"] = future["minute_id"] - HORIZON

future = future.rename(
    columns={"pressure": "future_pressure"}
)

paired = origin.merge(
    future,
    on=["sol", "minute_id"],
    how="inner",
    validate="one_to_one"
)

paired = paired.rename(
    columns={"pressure": "starting_pressure"}
)

paired["pressure_change"] = (
    paired["future_pressure"] -
    paired["starting_pressure"]
)

# Cyclical local solar time.
time_fraction = (
    paired["local_solar_seconds"] / 86400.0
)

paired["time_sin"] = np.sin(
    2 * np.pi * time_fraction
)

paired["time_cos"] = np.cos(
    2 * np.pi * time_fraction
)

print("Valid 60-minute pairs:", len(paired))
print("Average pressure change:", paired["pressure_change"].mean())
print("Pressure change standard deviation:",
      paired["pressure_change"].std())

print("\nPressure-change distribution:")
print(paired["pressure_change"].describe())


# ==================================================
# CHRONOLOGICAL SPLIT BY ORIGIN SOL
# ==================================================

train = paired[
    paired["sol"].between(*TRAIN_RANGE)
].copy()

val = paired[
    paired["sol"].between(*VAL_RANGE)
].copy()

test = paired[
    paired["sol"].between(*TEST_RANGE)
].copy()

print("\nCHRONOLOGICAL DATA SPLIT")
print("-" * 55)

for name, part in [
    ("Training", train),
    ("Validation", val),
    ("Testing", test)
]:
    print(
        f"{name:12s}: {len(part):7d} pairs | "
        f"{part['sol'].nunique():3d} Sols"
    )

assert set(train["sol"]).isdisjoint(set(val["sol"]))
assert set(train["sol"]).isdisjoint(set(test["sol"]))
assert set(val["sol"]).isdisjoint(set(test["sol"]))


# ==================================================
# MODEL FEATURES
# ==================================================

FEATURES = [
    "starting_pressure",
    "sol",
    "solar_longitude",
    "time_sin",
    "time_cos"
]

X_train = train[FEATURES]
y_train = train["pressure_change"]

X_val = val[FEATURES]
y_val = val["pressure_change"]

X_test = test[FEATURES]
y_test = test["pressure_change"]


# ==================================================
# DEFINE MODELS
# ==================================================

models = {

    "Linear Regression": make_pipeline(
        StandardScaler(),
        LinearRegression()
    ),

    "Polynomial Regression Degree 2": make_pipeline(
        StandardScaler(),
        PolynomialFeatures(
            degree=2,
            include_bias=False
        ),
        Ridge(alpha=10)
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=5,
        max_features=1.0,
        random_state=42,
        n_jobs=-1
    )
}


# ==================================================
# EVALUATION FUNCTION
# ==================================================

def evaluate(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


# ==================================================
# ZERO-CHANGE BASELINE
# ==================================================

# Baseline assumption:
# Pressure remains unchanged over the next 60 minutes.

baseline_val = np.zeros(len(y_val))
baseline_test = np.zeros(len(y_test))

val_baseline = evaluate(y_val, baseline_val)
test_baseline = evaluate(y_test, baseline_test)

print("\nZERO-PRESSURE-CHANGE BASELINE")
print("Validation:", val_baseline)
print("Testing:", test_baseline)


# ==================================================
# TRAIN AND EVALUATE
# ==================================================

results = []

for name, model in models.items():

    print("\n" + "=" * 65)
    print("MODEL:", name)
    print("=" * 65)

    print("Training...")
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    val_metrics = evaluate(y_val, val_pred)
    test_metrics = evaluate(y_test, test_pred)

    print("\nVALIDATION RESULTS")
    for metric, value in val_metrics.items():
        print(f"{metric}: {value:.5f}")

    print("\nUNSEEN TEST SOL RESULTS")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.5f}")

    # Save model separately.
    model_name = (
        name.lower()
        .replace(" ", "_")
        .replace("degree_2", "degree2")
    )

    model_path = (
        MODEL_DIR /
        f"pressure_change_60min_{model_name}.joblib"
    )

    joblib.dump(model, model_path)

    print("\nSaved:", model_path)

    # Save test predictions.
    output = test[
        [
            "sol",
            "mars_season",
            "minute_id",
            "local_solar_seconds",
            "starting_pressure",
            "future_pressure",
            "pressure_change"
        ]
    ].copy()

    output["predicted_pressure_change"] = test_pred

    output["predicted_future_pressure"] = (
        output["starting_pressure"] +
        output["predicted_pressure_change"]
    )

    output["absolute_error"] = np.abs(
        output["pressure_change"] -
        output["predicted_pressure_change"]
    )

    prediction_path = (
        RESULT_DIR /
        f"test_predictions_{model_name}.csv"
    )

    output.to_csv(prediction_path, index=False)

    results.append({
        "Model": name,
        "Validation_MAE": val_metrics["MAE"],
        "Validation_RMSE": val_metrics["RMSE"],
        "Validation_R2": val_metrics["R2"],
        "Test_MAE": test_metrics["MAE"],
        "Test_RMSE": test_metrics["RMSE"],
        "Test_R2": test_metrics["R2"],
        "Predicted_Mean_Change": test_pred.mean(),
        "Actual_Mean_Change": y_test.mean()
    })


# ==================================================
# SAVE COMPARISON
# ==================================================

results_df = pd.DataFrame(results)

baseline_row = pd.DataFrame([{
    "Model": "Zero-Change Baseline",
    "Validation_MAE": val_baseline["MAE"],
    "Validation_RMSE": val_baseline["RMSE"],
    "Validation_R2": val_baseline["R2"],
    "Test_MAE": test_baseline["MAE"],
    "Test_RMSE": test_baseline["RMSE"],
    "Test_R2": test_baseline["R2"],
    "Predicted_Mean_Change": 0.0,
    "Actual_Mean_Change": y_test.mean()
}])

results_df = pd.concat(
    [results_df, baseline_row],
    ignore_index=True
)

results_path = (
    RESULT_DIR / "pressure_change_60min_comparison.csv"
)

results_df.to_csv(results_path, index=False)

print("\n" + "=" * 75)
print("FINAL 60-MINUTE PRESSURE CHANGE MODEL COMPARISON")
print("=" * 75)

print(results_df.to_string(index=False))

print("\nResults saved:", results_path)
print("\nExperiment completed successfully.")
