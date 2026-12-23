import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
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

DATA_PATH = (
    "data/forecasting/REMS_Modeling_Dataset.csv"
)

MODEL_DIR = "models/atmospheric"
RESULT_DIR = "results/atmospheric"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

TARGET = "relative_humidity"


# Chronological split

TRAIN_START_SOL = 3903
TRAIN_END_SOL = 4249

VALIDATION_START_SOL = 4250
VALIDATION_END_SOL = 4384

FINAL_TRAIN_END_SOL = 4384

TEST_START_SOL = 4385
TEST_END_SOL = 4584


# ============================================================
# 2. MODEL C FEATURES
# ============================================================

FEATURES = [
    # Time features
    "sol",
    "local_solar_seconds",

    # Daily cyclic features
    "time_sin",
    "time_cos",

    # Seasonal features
    "solar_longitude",
    "season_sin",
    "season_cos",

    # Atmospheric features
    "ambient_temperature",
    "pressure",

    # Additional sensor temperatures
    "humidity_sensor_temperature",
    "boom1_air_temperature",
    "boom2_air_temperature"
]


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("\nLoading REMS modelling dataset...")

df = pd.read_csv(DATA_PATH)

print("Total records:", len(df))
print("Total Sols:", df["sol"].nunique())

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


# ============================================================
# 4. PREPARE DATA
# ============================================================

for col in FEATURES + [TARGET]:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Use only genuine humidity measurements.
# Missing humidity rows are excluded from training.

df = df.dropna(
    subset=[TARGET]
).copy()

# Remove invalid humidity values.

df = df[
    df[TARGET].between(0, 100)
].copy()

print("\nGENUINE HUMIDITY DATA")
print("=" * 70)

print("Available records:", len(df))


# ============================================================
# 5. CHRONOLOGICAL SPLIT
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
print("=" * 70)

print("Training records:", len(train))
print("Validation records:", len(validation))
print("Final training records:", len(final_train))
print("Testing records:", len(test))

if min(
    len(train),
    len(validation),
    len(final_train),
    len(test)
) == 0:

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

X_final_train = final_train[FEATURES]
y_final_train = final_train[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]


# ============================================================
# 7. DEFINE MODELS
# ============================================================

models = {

    "RandomForest": Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=24,
                min_samples_leaf=3,
                max_features=1.0,
                n_jobs=-1,
                random_state=42
            )
        )
    ]),

    "ExtraTrees": Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "model",
            ExtraTreesRegressor(
                n_estimators=200,
                max_depth=24,
                min_samples_leaf=3,
                max_features=1.0,
                n_jobs=-1,
                random_state=42
            )
        )
    ]),

    "HistGradientBoosting": Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "model",
            HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=42
            )
        )
    ])
}


# ============================================================
# 8. TRAIN AND VALIDATE
# ============================================================

print("\nTRAINING HUMIDITY MODEL C")
print("=" * 75)

validation_results = []

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_validation
    )

    predictions = np.clip(
        predictions,
        0,
        100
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

    validation_results.append({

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

validation_df = pd.DataFrame(
    validation_results
)

validation_df = validation_df.sort_values(
    by="Validation_MAE"
).reset_index(drop=True)

print("\nVALIDATION MODEL COMPARISON")
print("=" * 75)

print(validation_df.to_string(index=False))

validation_path = os.path.join(
    RESULT_DIR,
    "humidity_model_C_validation_comparison.csv"
)

validation_df.to_csv(
    validation_path,
    index=False
)

best_model_name = validation_df.iloc[0]["Model"]

print("\nSelected model:", best_model_name)


# ============================================================
# 10. RETRAIN SELECTED MODEL
# ============================================================

print("\nRetraining selected model...")

best_model = clone(
    models[best_model_name]
)

best_model.fit(
    X_final_train,
    y_final_train
)


# ============================================================
# 11. EVALUATE ON UNSEEN TEST SOLS
# ============================================================

print("\nEVALUATING ON UNSEEN TEST SOLS")
print("=" * 75)

test_predictions = best_model.predict(
    X_test
)

test_predictions = np.clip(
    test_predictions,
    0,
    100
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


# Mean baseline

mean_predictions = np.full(
    len(y_test),
    y_final_train.mean()
)

baseline_mae = mean_absolute_error(
    y_test,
    mean_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        mean_predictions
    )
)


# ============================================================
# 12. DISPLAY RESULTS
# ============================================================

print("\nFINAL HUMIDITY MODEL C RESULTS")
print("=" * 75)

print("Selected Model:", best_model_name)

print("Training Records:", len(final_train))

print("Testing Records:", len(test))

print("\nMODEL PERFORMANCE")

print("Test MAE:", round(test_mae, 4), "%")

print("Test RMSE:", round(test_rmse, 4), "%")

print("Test R2:", round(test_r2, 4))

print("\nMEAN BASELINE")

print("Baseline MAE:", round(baseline_mae, 4), "%")

print("Baseline RMSE:", round(baseline_rmse, 4), "%")


# ============================================================
# 13. SAVE TEST PREDICTIONS
# ============================================================

prediction_output = test[
    [
        "sol",
        "local_solar_seconds",
        "solar_longitude",
        "ambient_temperature",
        "pressure",
        "humidity_sensor_temperature",
        "boom1_air_temperature",
        "boom2_air_temperature",
        TARGET
    ]
].copy()

prediction_output = prediction_output.rename(
    columns={
        TARGET: "actual_humidity"
    }
)

prediction_output["predicted_humidity"] = (
    test_predictions
)

prediction_output["prediction_error"] = (
    prediction_output["actual_humidity"] -
    prediction_output["predicted_humidity"]
)

prediction_path = os.path.join(
    RESULT_DIR,
    "humidity_model_C_test_predictions.csv"
)

prediction_output.to_csv(
    prediction_path,
    index=False
)


# ============================================================
# 14. SAVE MODEL
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "humidity_model_C.joblib"
)

joblib.dump(
    best_model,
    model_path
)


# ============================================================
# 15. SAVE CONFIGURATION
# ============================================================

config = {

    "model_type": "Humidity Model C",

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

    "test_mae": float(test_mae),

    "test_rmse": float(test_rmse),

    "test_r2": float(test_r2)
}

config_path = os.path.join(
    MODEL_DIR,
    "humidity_model_C_config.json"
)

with open(config_path, "w") as f:

    json.dump(
        config,
        f,
        indent=4
    )


# ============================================================
# 16. SAVE METRICS
# ============================================================

metrics = {

    "Parameter": "Relative Humidity",

    "Model_Type": "Model C",

    "Selected_Model": best_model_name,

    "Training_Records": len(final_train),

    "Testing_Records": len(test),

    "Test_MAE": float(test_mae),

    "Test_RMSE": float(test_rmse),

    "Test_R2": float(test_r2),

    "Baseline_MAE": float(baseline_mae),

    "Baseline_RMSE": float(baseline_rmse)
}

metrics_path = os.path.join(
    RESULT_DIR,
    "humidity_model_C_test_metrics.csv"
)

pd.DataFrame(
    [metrics]
).to_csv(
    metrics_path,
    index=False
)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 75)

print("HUMIDITY MODEL C TRAINING COMPLETED")

print("=" * 75)

print("Selected model:", best_model_name)

print("Test MAE:", round(test_mae, 4), "%")

print("Test RMSE:", round(test_rmse, 4), "%")

print("Test R2:", round(test_r2, 4))

print("\nSAVED FILES")

print("Model:", model_path)

print("Configuration:", config_path)

print("Validation comparison:", validation_path)

print("Test metrics:", metrics_path)

print("Test predictions:", prediction_path)

print("\nALL HUMIDITY MODEL C OPERATIONS COMPLETED.")

