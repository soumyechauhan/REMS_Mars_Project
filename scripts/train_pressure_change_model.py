import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/forecasting/REMS_Modeling_Dataset.csv"

MODEL_DIR = "models/atmospheric"
RESULT_DIR = "results/atmospheric"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# Chronological split
TRAIN_START_SOL = 3903
TRAIN_END_SOL = 4249

VALIDATION_START_SOL = 4250
VALIDATION_END_SOL = 4384

FINAL_TRAIN_END_SOL = 4384

TEST_START_SOL = 4385
TEST_END_SOL = 4584

# One-hour forecasting horizon
FORECAST_MINUTES = 60

# Input features available at prediction time
FEATURES = [
    "sol",
    "local_solar_seconds",
    "time_sin",
    "time_cos",
    "solar_longitude",
    "season_sin",
    "season_cos"
]

TARGET = "pressure_change_60min"


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading REMS modelling dataset...")

df = pd.read_csv(DATA_PATH)

print("Original records:", len(df))
print("Available Sols:", df["sol"].nunique())

required_columns = FEATURES + [
    "minute_id",
    "pressure"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Ensure minute_id can be used for exact matching.
df["minute_id"] = pd.to_numeric(
    df["minute_id"], errors="coerce"
)

df["pressure"] = pd.to_numeric(
    df["pressure"], errors="coerce"
)

df = df.dropna(
    subset=["minute_id", "pressure"]
).copy()

df["minute_id"] = df["minute_id"].astype("int64")


# ============================================================
# 3. CREATE 60-MINUTE PRESSURE CHANGE TARGET
# ============================================================

print("\nCreating 60-minute pressure change target...")

# Create a lookup table containing future pressure.
future_pressure = df[
    ["minute_id", "pressure"]
].copy()

future_pressure = future_pressure.rename(
    columns={
        "minute_id": "future_minute_id",
        "pressure": "future_pressure"
    }
)

# Find the measurement exactly 60 minutes after
# the current measurement.
df["future_minute_id"] = (
    df["minute_id"] + FORECAST_MINUTES
)

df = df.merge(
    future_pressure,
    on="future_minute_id",
    how="left"
)

# Pressure change = future pressure - current pressure
df[TARGET] = (
    df["future_pressure"] - df["pressure"]
)

# Remove rows without a valid future pressure.
df = df.dropna(
    subset=FEATURES + [
        "pressure",
        "future_pressure",
        TARGET
    ]
).copy()

print("Records with valid 60-minute targets:", len(df))

print(
    "Pressure change statistics:\n",
    df[TARGET].describe()
)


# ============================================================
# 4. CREATE CHRONOLOGICAL TRAIN / VALIDATION / TEST SETS
# ============================================================

train = df[
    (df["sol"] >= TRAIN_START_SOL) &
    (df["sol"] <= TRAIN_END_SOL)
].copy()

validation = df[
    (df["sol"] >= VALIDATION_START_SOL) &
    (df["sol"] <= VALIDATION_END_SOL)
].copy()

final_train = df[
    (df["sol"] >= TRAIN_START_SOL) &
    (df["sol"] <= FINAL_TRAIN_END_SOL)
].copy()

test = df[
    (df["sol"] >= TEST_START_SOL) &
    (df["sol"] <= TEST_END_SOL)
].copy()

print("\nDATA SPLIT")
print("=" * 65)

print("Training records:", len(train))
print("Validation records:", len(validation))
print("Final training records:", len(final_train))
print("Testing records:", len(test))

if min(len(train), len(validation), len(final_train), len(test)) == 0:
    raise ValueError(
        "One or more data splits are empty. Check Sol ranges."
    )


# ============================================================
# 5. PREPARE FEATURES AND TARGETS
# ============================================================

X_train = train[FEATURES]
y_train = train[TARGET]

X_validation = validation[FEATURES]
y_validation = validation[TARGET]

X_final_train = final_train[FEATURES]
y_final_train = final_train[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]


# ============================================================
# 6. DEFINE CANDIDATE MODELS
# ============================================================

models = {

    "RandomForest": RandomForestRegressor(
        n_estimators=150,
        max_depth=24,
        min_samples_leaf=3,
        max_features=1.0,
        n_jobs=-1,
        random_state=42
    ),

    "ExtraTrees": ExtraTreesRegressor(
        n_estimators=150,
        max_depth=24,
        min_samples_leaf=3,
        max_features=1.0,
        n_jobs=-1,
        random_state=42
    ),

    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=42
    )
}


# ============================================================
# 7. VALIDATION MODEL COMPARISON
# ============================================================

print("\nTRAINING PRESSURE CHANGE MODELS")
print("=" * 65)

validation_results = []

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    mae = mean_absolute_error(
        y_validation,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_validation,
            predictions
        )
    )

    r2 = r2_score(
        y_validation,
        predictions
    )

    validation_results.append({
        "Model": model_name,
        "Validation_MAE": mae,
        "Validation_RMSE": rmse,
        "Validation_R2": r2
    })

    print("Validation MAE:", round(mae, 4))
    print("Validation RMSE:", round(rmse, 4))
    print("Validation R2:", round(r2, 4))


# ============================================================
# 8. SELECT BEST MODEL
# ============================================================

validation_df = pd.DataFrame(validation_results)

validation_df = validation_df.sort_values(
    by="Validation_MAE"
).reset_index(drop=True)

validation_path = os.path.join(
    RESULT_DIR,
    "pressure_change_validation_comparison.csv"
)

validation_df.to_csv(
    validation_path,
    index=False
)

best_model_name = validation_df.iloc[0]["Model"]

print("\nVALIDATION MODEL COMPARISON")
print("=" * 75)
print(validation_df.to_string(index=False))

print("\nSelected model:", best_model_name)


# ============================================================
# 9. RETRAIN SELECTED MODEL ON TRAIN + VALIDATION DATA
# ============================================================

print("\nRetraining selected model on all training and validation data...")

best_model = models[best_model_name]

best_model.fit(
    X_final_train,
    y_final_train
)


# ============================================================
# 10. EVALUATE ON UNSEEN TEST SOLS
# ============================================================

print("\nEVALUATING ON UNSEEN TEST SOLS")
print("=" * 65)

test_predictions = best_model.predict(X_test)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

test_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        test_predictions
    )
)

test_r2 = r2_score(
    y_test,
    test_predictions
)

# Zero-change baseline:
# Predict that pressure will remain unchanged.
zero_predictions = np.zeros(len(y_test))

baseline_mae = mean_absolute_error(
    y_test,
    zero_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        zero_predictions
    )
)

baseline_r2 = r2_score(
    y_test,
    zero_predictions
)

print("\nPRESSURE CHANGE TEST RESULTS")
print("=" * 65)

print("Selected Model:", best_model_name)

print("Test Records:", len(test))

print("Test MAE:", round(test_mae, 4), "Pa")
print("Test RMSE:", round(test_rmse, 4), "Pa")
print("Test R2:", round(test_r2, 4))

print("\nZERO-CHANGE BASELINE")
print("-" * 65)

print("Baseline MAE:", round(baseline_mae, 4), "Pa")
print("Baseline RMSE:", round(baseline_rmse, 4), "Pa")
print("Baseline R2:", round(baseline_r2, 4))

print("\nMEAN PRESSURE CHANGE")
print("-" * 65)

print("Actual mean change:", round(y_test.mean(), 4), "Pa")
print("Predicted mean change:", round(test_predictions.mean(), 4), "Pa")


# ============================================================
# 11. RECONSTRUCT FUTURE ABSOLUTE PRESSURE
# ============================================================

predicted_future_pressure = (
    test["pressure"].to_numpy() + test_predictions
)

actual_future_pressure = (
    test["future_pressure"].to_numpy()
)

future_pressure_mae = mean_absolute_error(
    actual_future_pressure,
    predicted_future_pressure
)

future_pressure_rmse = np.sqrt(
    mean_squared_error(
        actual_future_pressure,
        predicted_future_pressure
    )
)

print("\nRECONSTRUCTED FUTURE PRESSURE")
print("-" * 65)

print(
    "Future pressure MAE:",
    round(future_pressure_mae, 4),
    "Pa"
)

print(
    "Future pressure RMSE:",
    round(future_pressure_rmse, 4),
    "Pa"
)


# ============================================================
# 12. SAVE TEST PREDICTIONS
# ============================================================

prediction_output = test[
    [
        "sol",
        "minute_id",
        "local_solar_seconds",
        "solar_longitude",
        "pressure",
        "future_pressure",
        TARGET
    ]
].copy()

prediction_output = prediction_output.rename(
    columns={
        "pressure": "current_pressure",
        "future_pressure": "actual_future_pressure",
        TARGET: "actual_pressure_change"
    }
)

prediction_output["predicted_pressure_change"] = (
    test_predictions
)

prediction_output["predicted_future_pressure"] = (
    predicted_future_pressure
)

prediction_output["pressure_change_error"] = (
    prediction_output["actual_pressure_change"] -
    prediction_output["predicted_pressure_change"]
)

prediction_output["future_pressure_error"] = (
    prediction_output["actual_future_pressure"] -
    prediction_output["predicted_future_pressure"]
)

prediction_path = os.path.join(
    RESULT_DIR,
    "pressure_change_test_predictions.csv"
)

prediction_output.to_csv(
    prediction_path,
    index=False
)


# ============================================================
# 13. SAVE FINAL METRICS
# ============================================================

metrics = {
    "Parameter": "Pressure Change (60 minutes)",
    "Selected_Model": best_model_name,
    "Training_Records": len(final_train),
    "Testing_Records": len(test),

    "Test_MAE": float(test_mae),
    "Test_RMSE": float(test_rmse),
    "Test_R2": float(test_r2),

    "Zero_Baseline_MAE": float(baseline_mae),
    "Zero_Baseline_RMSE": float(baseline_rmse),
    "Zero_Baseline_R2": float(baseline_r2),

    "Actual_Mean_Change": float(y_test.mean()),
    "Predicted_Mean_Change": float(test_predictions.mean()),

    "Future_Pressure_MAE": float(future_pressure_mae),
    "Future_Pressure_RMSE": float(future_pressure_rmse)
}

metrics_path = os.path.join(
    RESULT_DIR,
    "pressure_change_test_metrics.json"
)

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)

metrics_csv_path = os.path.join(
    RESULT_DIR,
    "pressure_change_test_metrics.csv"
)

pd.DataFrame([metrics]).to_csv(
    metrics_csv_path,
    index=False
)


# ============================================================
# 14. SAVE MODEL
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "pressure_change_60min_model.joblib"
)

joblib.dump(
    best_model,
    model_path
)

config = {
    "parameter": "pressure_change",
    "forecast_horizon_minutes": FORECAST_MINUTES,
    "selected_model": best_model_name,
    "features": FEATURES,
    "target": TARGET,
    "training_sol_range": [
        TRAIN_START_SOL,
        FINAL_TRAIN_END_SOL
    ],
    "testing_sol_range": [
        TEST_START_SOL,
        TEST_END_SOL
    ],
    "target_definition": (
        "future_pressure - current_pressure"
    )
}

config_path = os.path.join(
    MODEL_DIR,
    "pressure_change_60min_config.json"
)

with open(config_path, "w") as f:
    json.dump(config, f, indent=4)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 75)
print("FINAL PRESSURE CHANGE MODEL RESULTS")
print("=" * 75)

print("Selected Model:", best_model_name)
print("Training Records:", len(final_train))
print("Testing Records:", len(test))

print("\nPRESSURE CHANGE METRICS")
print("-" * 75)
print("MAE:", round(test_mae, 4), "Pa")
print("RMSE:", round(test_rmse, 4), "Pa")
print("R2:", round(test_r2, 4))

print("\nZERO-CHANGE BASELINE")
print("-" * 75)
print("MAE:", round(baseline_mae, 4), "Pa")
print("RMSE:", round(baseline_rmse, 4), "Pa")

print("\nRECONSTRUCTED FUTURE PRESSURE")
print("-" * 75)
print("MAE:", round(future_pressure_mae, 4), "Pa")
print("RMSE:", round(future_pressure_rmse, 4), "Pa")

print("\nSAVED FILES")
print("-" * 75)
print("Model:", model_path)
print("Configuration:", config_path)
print("Validation comparison:", validation_path)
print("Test metrics:", metrics_csv_path)
print("Test predictions:", prediction_path)

print("\nPRESSURE CHANGE MODEL TRAINED SUCCESSFULLY.")

