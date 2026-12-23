import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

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

INPUT_PATH = (
    "data/forecasting/REMS_Modeling_Dataset.csv"
)

OUTPUT_PATH = (
    "data/forecasting/"
    "REMS_Modeling_Dataset_Humidity_Imputed.csv"
)

MODEL_DIR = "models/atmospheric"
RESULT_DIR = "results/atmospheric"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# Chronological data split
TRAIN_START_SOL = 3903
TRAIN_END_SOL = 4249

VALIDATION_START_SOL = 4250
VALIDATION_END_SOL = 4384

TEST_START_SOL = 4385
TEST_END_SOL = 4584

TARGET = "relative_humidity"


# ============================================================
# 2. FEATURES
# ============================================================

# These features are available independently of humidity.
# No other humidity-derived columns are used.

FEATURES = [
    "sol",
    "local_solar_seconds",
    "time_sin",
    "time_cos",
    "solar_longitude",
    "season_sin",
    "season_cos",
    "ambient_temperature",
    "pressure",
    "humidity_sensor_temperature",
    "boom1_air_temperature",
    "boom2_air_temperature"
]


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("\nLoading REMS dataset...")

df = pd.read_csv(INPUT_PATH)

print("Total records:", len(df))
print("Total Sols:", df["sol"].nunique())

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="coerce"
)

# Keep a copy of original humidity values.
original_humidity = df[TARGET].copy()

missing_mask = original_humidity.isna()

print("\nHUMIDITY DATA STATUS")
print("=" * 65)

print("Total records:", len(df))
print("Available humidity:", original_humidity.notna().sum())
print("Missing humidity:", missing_mask.sum())

print(
    "Missing percentage:",
    round(missing_mask.mean() * 100, 3),
    "%"
)


# ============================================================
# 4. PREPARE TRAINING DATA
# ============================================================

observed = df[
    original_humidity.notna()
].copy()

# Remove physically invalid target values if any.
observed = observed[
    observed[TARGET].between(0, 100)
].copy()

print(
    "\nValid observed humidity records:",
    len(observed)
)


# ============================================================
# 5. CHRONOLOGICAL SPLIT
# ============================================================

train = observed[
    (observed["sol"] >= TRAIN_START_SOL) &
    (observed["sol"] <= TRAIN_END_SOL)
].copy()

validation = observed[
    (observed["sol"] >= VALIDATION_START_SOL) &
    (observed["sol"] <= VALIDATION_END_SOL)
].copy()

test = observed[
    (observed["sol"] >= TEST_START_SOL) &
    (observed["sol"] <= TEST_END_SOL)
].copy()

print("\nDATA SPLIT")
print("=" * 65)

print("Training records:", len(train))
print("Validation records:", len(validation))
print("Testing records:", len(test))

if min(len(train), len(validation), len(test)) == 0:
    raise ValueError(
        "One or more data splits are empty."
    )


# ============================================================
# 6. PREPARE FEATURES AND TARGETS
# ============================================================

X_train = train[FEATURES]
y_train = train[TARGET]

X_validation = validation[FEATURES]
y_validation = validation[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]


# ============================================================
# 7. DEFINE MODELS
# ============================================================

models = {

    "RandomForest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=150,
            max_depth=24,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=42
        ))
    ]),

    "ExtraTrees": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesRegressor(
            n_estimators=150,
            max_depth=24,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=42
        ))
    ]),

    "HistGradientBoosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42
        ))
    ])
}


# ============================================================
# 8. TRAIN AND COMPARE MODELS
# ============================================================

print("\nTRAINING HUMIDITY IMPUTATION MODELS")
print("=" * 75)

results = []

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_validation
    )

    # Relative humidity must remain between 0 and 100%.
    predictions = np.clip(
        predictions, 0, 100
    )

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

    results.append({
        "Model": model_name,
        "Validation_MAE": mae,
        "Validation_RMSE": rmse,
        "Validation_R2": r2
    })

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))


# ============================================================
# 9. SELECT BEST MODEL
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Validation_MAE"
).reset_index(drop=True)

print("\nVALIDATION MODEL COMPARISON")
print("=" * 75)

print(results_df.to_string(index=False))

validation_path = os.path.join(
    RESULT_DIR,
    "humidity_imputation_validation_comparison.csv"
)

results_df.to_csv(
    validation_path,
    index=False
)

best_model_name = results_df.iloc[0]["Model"]

print("\nSelected model:", best_model_name)


# ============================================================
# 10. EVALUATE ON UNSEEN TEST SOLS
# ============================================================

print("\nEVALUATING ON UNSEEN TEST SOLS")
print("=" * 75)

# Refit the selected model using training + validation.
development_data = observed[
    (observed["sol"] >= TRAIN_START_SOL) &
    (observed["sol"] <= VALIDATION_END_SOL)
].copy()

X_development = development_data[FEATURES]
y_development = development_data[TARGET]

selected_model = models[best_model_name]

selected_model.fit(
    X_development,
    y_development
)

test_predictions = selected_model.predict(
    X_test
)

test_predictions = np.clip(
    test_predictions, 0, 100
)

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

print("\nHUMIDITY IMPUTATION TEST RESULTS")
print("=" * 75)

print("Selected Model:", best_model_name)
print("Test Records:", len(test))

print("Test MAE:", round(test_mae, 4), "%")
print("Test RMSE:", round(test_rmse, 4), "%")
print("Test R2:", round(test_r2, 4))


# ============================================================
# 11. SAVE TEST PREDICTIONS
# ============================================================

test_output = pd.DataFrame({
    "sol": test["sol"].to_numpy(),
    "actual_humidity": y_test.to_numpy(),
    "predicted_humidity": test_predictions
})

test_output["prediction_error"] = (
    test_output["actual_humidity"] -
    test_output["predicted_humidity"]
)

test_output_path = os.path.join(
    RESULT_DIR,
    "humidity_imputation_test_predictions.csv"
)

test_output.to_csv(
    test_output_path,
    index=False
)


# ============================================================
# 12. RETRAIN FINAL IMPUTATION MODEL
# ============================================================

print("\nTraining final imputation model...")
print("Using all genuine humidity measurements.")

final_model = models[best_model_name]

final_model.fit(
    observed[FEATURES],
    observed[TARGET]
)


# ============================================================
# 13. PREDICT MISSING HUMIDITY VALUES
# ============================================================

print("\nPredicting missing humidity values...")

imputed_df = df.copy()

# Mark original measurements.
imputed_df["humidity_source"] = np.where(
    original_humidity.notna(),
    "measured",
    "missing"
)

# Predict only missing humidity records.
if missing_mask.sum() > 0:

    missing_features = imputed_df.loc[
        missing_mask, FEATURES
    ]

    predicted_missing = final_model.predict(
        missing_features
    )

    predicted_missing = np.clip(
        predicted_missing, 0, 100
    )

    imputed_df.loc[
        missing_mask, TARGET
    ] = predicted_missing

    imputed_df.loc[
        missing_mask, "humidity_source"
    ] = "imputed"

# Original measured values remain unchanged.
assert np.array_equal(
    imputed_df.loc[original_humidity.notna(), TARGET].to_numpy(),
    original_humidity.loc[original_humidity.notna()].to_numpy()
)

print(
    "Newly imputed records:",
    missing_mask.sum()
)

print(
    "Remaining missing humidity:",
    imputed_df[TARGET].isna().sum()
)


# ============================================================
# 14. SAVE IMPUTED DATASET
# ============================================================

imputed_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nImputed dataset saved:")
print(OUTPUT_PATH)


# ============================================================
# 15. SAVE FINAL MODEL
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "humidity_imputation_model.joblib"
)

joblib.dump(
    final_model,
    model_path
)

config = {
    "parameter": "relative_humidity",
    "selected_model": best_model_name,
    "features": FEATURES,
    "target": TARGET,
    "training_sol_range": [
        TRAIN_START_SOL,
        TEST_END_SOL
    ],
    "validation_sol_range": [
        VALIDATION_START_SOL,
        VALIDATION_END_SOL
    ],
    "test_sol_range": [
        TEST_START_SOL,
        TEST_END_SOL
    ],
    "imputed_records": int(missing_mask.sum()),
    "test_mae": float(test_mae),
    "test_rmse": float(test_rmse),
    "test_r2": float(test_r2)
}

config_path = os.path.join(
    MODEL_DIR,
    "humidity_imputation_config.json"
)

with open(config_path, "w") as f:
    json.dump(config, f, indent=4)


# ============================================================
# 16. SAVE METRICS
# ============================================================

metrics = {
    "Parameter": "Relative Humidity Imputation",
    "Selected_Model": best_model_name,
    "Training_Records": len(development_data),
    "Testing_Records": len(test),
    "Imputed_Records": int(missing_mask.sum()),
    "Test_MAE": float(test_mae),
    "Test_RMSE": float(test_rmse),
    "Test_R2": float(test_r2)
}

metrics_path = os.path.join(
    RESULT_DIR,
    "humidity_imputation_test_metrics.csv"
)

pd.DataFrame([metrics]).to_csv(
    metrics_path,
    index=False
)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 75)
print("FINAL HUMIDITY IMPUTATION RESULTS")
print("=" * 75)

print("Selected Model:", best_model_name)

print("Original Records:", len(df))
print("Original Missing Humidity:", missing_mask.sum())

print("Imputed Records:", missing_mask.sum())

print("\nTEST PERFORMANCE")
print("-" * 75)

print("MAE:", round(test_mae, 4), "%")
print("RMSE:", round(test_rmse, 4), "%")
print("R2:", round(test_r2, 4))

print("\nSAVED FILES")
print("-" * 75)

print("Imputed Dataset:", OUTPUT_PATH)
print("Trained Model:", model_path)
print("Model Configuration:", config_path)
print("Validation Comparison:", validation_path)
print("Test Metrics:", metrics_path)
print("Test Predictions:", test_output_path)

print("\nHUMIDITY IMPUTATION COMPLETED SUCCESSFULLY.")
