import os
import json
import warnings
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

warnings.filterwarnings("ignore")

# =====================================================
# CONFIGURATION
# =====================================================

DATA_PATH = (
    "data/forecasting/"
    "REMS_Modeling_Dataset.csv"
)

MODEL_DIR = "models/atmospheric"
RESULT_DIR = "results/atmospheric"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

TARGETS = {
    "temperature": "ambient_temperature",
    "pressure": "pressure",
    "humidity": "relative_humidity"
}

FEATURES = [
    "sol",
    "local_solar_seconds",
    "time_sin",
    "time_cos",
    "solar_longitude",
    "season_sin",
    "season_cos"
]

TRAIN_START = 3903
VALIDATION_START = 4250
TEST_START = 4385
TEST_END = 4584

# =====================================================
# MODEL DEFINITIONS
# =====================================================

def create_models():

    models = {

        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=25,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features=1.0,
            n_jobs=-1,
            random_state=42
        ),

        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=25,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features=1.0,
            n_jobs=-1,
            random_state=42
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42
        )

    }

    return models


# =====================================================
# METRIC CALCULATION
# =====================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(
        actual,
        predicted
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# =====================================================
# LOAD DATASET
# =====================================================

print("\nLoading modelling dataset...")

df = pd.read_csv(DATA_PATH)

df = df.sort_values(
    ["sol", "local_solar_seconds"]
).reset_index(drop=True)

print("\nDataset shape:", df.shape)

print(
    "Sol range:",
    df["sol"].min(),
    "to",
    df["sol"].max()
)

print("Unique Sols:", df["sol"].nunique())


# =====================================================
# VALIDATE FEATURES
# =====================================================

required_columns = FEATURES + [
    "ambient_temperature",
    "pressure",
    "relative_humidity"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[FEATURES].isnull().any().any():
    raise ValueError(
        "Input features contain missing values."
    )

# =====================================================
# CHRONOLOGICAL SPLITTING
# =====================================================

train_df = df[
    (df["sol"] >= TRAIN_START) &
    (df["sol"] < VALIDATION_START)
].copy()

validation_df = df[
    (df["sol"] >= VALIDATION_START) &
    (df["sol"] < TEST_START)
].copy()

final_train_df = df[
    (df["sol"] >= TRAIN_START) &
    (df["sol"] < TEST_START)
].copy()

test_df = df[
    (df["sol"] >= TEST_START) &
    (df["sol"] <= TEST_END)
].copy()

print("\n" + "=" * 65)
print("CHRONOLOGICAL DATA SPLIT")
print("=" * 65)

print(
    "Initial training:",
    train_df["sol"].min(),
    "-",
    train_df["sol"].max(),
    "| Records:",
    len(train_df)
)

print(
    "Validation:",
    validation_df["sol"].min(),
    "-",
    validation_df["sol"].max(),
    "| Records:",
    len(validation_df)
)

print(
    "Final training:",
    final_train_df["sol"].min(),
    "-",
    final_train_df["sol"].max(),
    "| Records:",
    len(final_train_df)
)

print(
    "Testing:",
    test_df["sol"].min(),
    "-",
    test_df["sol"].max(),
    "| Records:",
    len(test_df)
)

if train_df.empty or validation_df.empty or test_df.empty:
    raise ValueError("One or more dataset splits are empty.")

# =====================================================
# STORE RESULTS
# =====================================================

validation_results = []

final_test_results = []

all_test_predictions = []

selected_models = {}

# =====================================================
# TRAIN EACH ATMOSPHERIC PARAMETER
# =====================================================

for parameter, target in TARGETS.items():

    print("\n\n")
    print("#" * 70)
    print(f"TRAINING MODEL: {parameter.upper()}")
    print("#" * 70)

    # -------------------------------------------------
    # Remove missing target values separately
    # -------------------------------------------------

    train_valid = train_df.dropna(
        subset=[target]
    ).copy()

    val_valid = validation_df.dropna(
        subset=[target]
    ).copy()

    final_train_valid = final_train_df.dropna(
        subset=[target]
    ).copy()

    test_valid = test_df.dropna(
        subset=[target]
    ).copy()

    print("\nValid training records:", len(train_valid))
    print("Valid validation records:", len(val_valid))
    print("Valid final training records:", len(final_train_valid))
    print("Valid testing records:", len(test_valid))

    if min(
        len(train_valid),
        len(val_valid),
        len(final_train_valid),
        len(test_valid)
    ) == 0:
        raise ValueError(
            f"Insufficient valid records for {parameter}"
        )

    X_train = train_valid[FEATURES]
    y_train = train_valid[target]

    X_val = val_valid[FEATURES]
    y_val = val_valid[target]

    # -------------------------------------------------
    # Compare algorithms on validation data
    # -------------------------------------------------

    models = create_models()

    best_model_name = None
    best_validation_mae = float("inf")

    best_model = None

    for model_name, model in models.items():

        print("\nTraining:", model_name)

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(X_val)

        metrics = calculate_metrics(
            y_val,
            predictions
        )

        print(
            f"Validation MAE: {metrics['MAE']:.4f}"
        )

        print(
            f"Validation RMSE: {metrics['RMSE']:.4f}"
        )

        print(
            f"Validation R2: {metrics['R2']:.4f}"
        )

        validation_results.append({

            "Parameter": parameter,
            "Model": model_name,
            "Validation_MAE": metrics["MAE"],
            "Validation_RMSE": metrics["RMSE"],
            "Validation_R2": metrics["R2"]

        })

        if metrics["MAE"] < best_validation_mae:

            best_validation_mae = metrics["MAE"]

            best_model_name = model_name

            best_model = model

    # -------------------------------------------------
    # Select best algorithm
    # -------------------------------------------------

    print("\nSelected model:", best_model_name)

    selected_models[parameter] = best_model_name

    # -------------------------------------------------
    # Retrain using all training + validation Sols
    # -------------------------------------------------

    print("\nRetraining selected model...")

    X_final_train = final_train_valid[FEATURES]

    y_final_train = final_train_valid[target]

    best_model.fit(
        X_final_train,
        y_final_train
    )

    # -------------------------------------------------
    # Evaluate on completely unseen testing Sols
    # -------------------------------------------------

    X_test = test_valid[FEATURES]

    y_test = test_valid[target]

    test_predictions = best_model.predict(X_test)

    test_metrics = calculate_metrics(
        y_test,
        test_predictions
    )

    print("\nFINAL TEST RESULTS")

    print("Parameter:", parameter)

    print("Selected model:", best_model_name)

    print(
        f"Test MAE: {test_metrics['MAE']:.4f}"
    )

    print(
        f"Test RMSE: {test_metrics['RMSE']:.4f}"
    )

    print(
        f"Test R2: {test_metrics['R2']:.4f}"
    )

    # -------------------------------------------------
    # Save final model
    # -------------------------------------------------

    model_path = os.path.join(
        MODEL_DIR,
        f"{parameter}_model.joblib"
    )

    joblib.dump(
        best_model,
        model_path
    )

    print("\nSaved model:", model_path)

    # -------------------------------------------------
    # Store final metrics
    # -------------------------------------------------

    final_test_results.append({

        "Parameter": parameter,
        "Selected_Model": best_model_name,
        "Training_Records": len(final_train_valid),
        "Testing_Records": len(test_valid),
        "Test_MAE": test_metrics["MAE"],
        "Test_RMSE": test_metrics["RMSE"],
        "Test_R2": test_metrics["R2"]

    })

    # -------------------------------------------------
    # Store individual predictions
    # -------------------------------------------------

    prediction_df = test_valid[
        [
            "sol",
            "lmst",
            "local_solar_seconds",
            "solar_longitude"
        ]
    ].copy()

    prediction_df["Parameter"] = parameter

    prediction_df["Actual"] = y_test.values

    prediction_df["Predicted"] = test_predictions

    prediction_df["Absolute_Error"] = np.abs(
        y_test.values - test_predictions
    )

    all_test_predictions.append(
        prediction_df
    )


# =====================================================
# SAVE VALIDATION RESULTS
# =====================================================

validation_results_df = pd.DataFrame(
    validation_results
)

validation_path = os.path.join(
    RESULT_DIR,
    "validation_model_comparison.csv"
)

validation_results_df.to_csv(
    validation_path,
    index=False
)


# =====================================================
# SAVE FINAL TEST RESULTS
# =====================================================

final_results_df = pd.DataFrame(
    final_test_results
)

final_path = os.path.join(
    RESULT_DIR,
    "final_test_metrics.csv"
)

final_results_df.to_csv(
    final_path,
    index=False
)


# =====================================================
# SAVE INDIVIDUAL PREDICTIONS
# =====================================================

predictions_df = pd.concat(
    all_test_predictions,
    ignore_index=True
)

prediction_path = os.path.join(
    RESULT_DIR,
    "test_predictions.csv"
)

predictions_df.to_csv(
    prediction_path,
    index=False
)


# =====================================================
# SAVE MODEL CONFIGURATION
# =====================================================

configuration = {

    "features": FEATURES,

    "targets": TARGETS,

    "selected_models": selected_models,

    "training_sol_range": [
        TRAIN_START,
        TEST_START - 1
    ],

    "testing_sol_range": [
        TEST_START,
        TEST_END
    ]

}

with open(
    os.path.join(MODEL_DIR, "model_config.json"),
    "w"
) as f:

    json.dump(
        configuration,
        f,
        indent=4
    )


# =====================================================
# FINAL REPORT
# =====================================================

print("\n\n")
print("=" * 75)
print("FINAL ATMOSPHERIC MODEL COMPARISON")
print("=" * 75)

print(
    final_results_df.to_string(index=False)
)

print("\nValidation comparison saved:")
print(validation_path)

print("\nFinal test metrics saved:")
print(final_path)

print("\nIndividual predictions saved:")
print(prediction_path)

print("\nTrained models saved in:")
print(MODEL_DIR)

print("\nALL MODELS TRAINED SUCCESSFULLY.")
