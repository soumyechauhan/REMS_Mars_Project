import json
import shutil
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from pressure_model_utils import (
    BASE_FEATURES,
    build_pressure_features,
    PressureModelBundle,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path.home() / "REMS_Mars_Project"

DATASET_PATH = (
    PROJECT_DIR /
    "data/forecasting/REMS_Modeling_Dataset.csv"
)

MODEL_DIR = PROJECT_DIR / "models/atmospheric"

RESULT_DIR = PROJECT_DIR / "results/atmospheric"

MODEL_PATH = (
    MODEL_DIR / "pressure_model.joblib"
)

PREVIOUS_MODEL_BACKUP = (
    MODEL_DIR / "pressure_model_previous.joblib"
)

CONFIG_PATH = (
    MODEL_DIR / "pressure_model_config.json"
)


# ============================================================
# DATASET SPLIT
# ============================================================

TRAIN_START_SOL = 3903
TRAIN_END_SOL = 4384

FIT_END_SOL = 4284

VALIDATION_START_SOL = 4285
VALIDATION_END_SOL = 4384

TEST_START_SOL = 4385
TEST_END_SOL = 4584


# ============================================================
# MODEL CONFIGURATIONS
# ============================================================

def create_ridge():

    return Ridge(
        alpha=20.0,
        solver="lsqr"
    )


def create_histgb_small():

    return HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=80,
        l2_regularization=10.0,
        early_stopping=False,
        random_state=42
    )


def create_histgb_large():

    return HistGradientBoostingRegressor(
        max_iter=350,
        learning_rate=0.03,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=20.0,
        early_stopping=False,
        random_state=42
    )


def create_residual_model():

    return HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.035,
        max_leaf_nodes=15,
        min_samples_leaf=80,
        l2_regularization=20.0,
        early_stopping=False,
        random_state=42
    )


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    print("\nLoading existing REMS dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    df = pd.read_csv(DATASET_PATH)

    required = [
        "sol",
        "local_solar_seconds",
        "solar_longitude",
        "pressure",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    for column in required:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=required
    )

    df["sol"] = df["sol"].astype(int)

    # Use the same Sol range as the existing model evaluation.
    df = df[
        df["sol"].between(
            TRAIN_START_SOL,
            TEST_END_SOL
        )
    ].copy()

    # Remove invalid pressure values.
    # Do not use -999 or zero as valid pressure measurements.
    df = df[
        df["pressure"] > 0
    ].copy()

    df = df.sort_values(
        ["sol", "local_solar_seconds"]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No valid pressure records found."
        )

    print("\nDATASET INFORMATION")
    print("=" * 65)

    print(f"Total valid records: {len(df):,}")
    print(f"First Sol: {df['sol'].min()}")
    print(f"Last Sol: {df['sol'].max()}")

    print(
        f"Pressure range: "
        f"{df['pressure'].min():.3f} - "
        f"{df['pressure'].max():.3f} Pa"
    )

    print(
        f"Mean pressure: "
        f"{df['pressure'].mean():.3f} Pa"
    )

    return df


# ============================================================
# EVALUATION METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    bias = np.mean(
        predicted - actual
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "Bias": float(bias),
        "Actual_Mean": float(np.mean(actual)),
        "Predicted_Mean": float(np.mean(predicted)),
    }


# ============================================================
# FIT SEASONAL RIDGE + RESIDUAL MODEL
# ============================================================

def fit_residual_bundle(X, y, groups):

    print(
        "\nGenerating out-of-fold seasonal predictions..."
    )

    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)

    unique_groups = np.unique(groups)

    if len(unique_groups) < 3:
        raise ValueError(
            "Not enough distinct Sols for residual cross-fitting."
        )

    n_splits = min(
        5,
        len(unique_groups)
    )

    group_cv = GroupKFold(
        n_splits=n_splits
    )

    oof_predictions = np.zeros(
        len(y),
        dtype=float
    )

    # Each Sol is held out from its fold's Ridge model.
    for fold, (train_index, validation_index) in enumerate(
        group_cv.split(X, y, groups),
        start=1
    ):

        print(
            f"Residual cross-fit fold {fold}/{n_splits}"
        )

        model = create_ridge()

        model.fit(
            X.iloc[train_index],
            y[train_index]
        )

        oof_predictions[validation_index] = (
            model.predict(
                X.iloc[validation_index]
            )
        )

    # Residual targets are generated from out-of-fold
    # seasonal predictions rather than in-sample predictions.
    residuals = y - oof_predictions

    print("\nTraining final seasonal Ridge model...")

    seasonal_model = create_ridge()

    seasonal_model.fit(
        X,
        y
    )

    print("Training residual HistGradientBoosting model...")

    residual_model = create_residual_model()

    residual_model.fit(
        X,
        residuals
    )

    return PressureModelBundle(
        model_type="ridge_residual",
        primary_model=seasonal_model,
        residual_model=residual_model
    )


# ============================================================
# FIT CANDIDATE MODELS
# ============================================================

def fit_candidate(name, X, y, groups):

    print("\n" + "-" * 65)
    print(f"TRAINING: {name}")
    print("-" * 65)

    y = np.asarray(y, dtype=float)

    if name == "Seasonal_Ridge":

        model = create_ridge()

        model.fit(
            X,
            y
        )

        return PressureModelBundle(
            model_type="seasonal_ridge",
            primary_model=model
        )

    elif name == "HistGB_Small":

        model = create_histgb_small()

        model.fit(
            X,
            y
        )

        return PressureModelBundle(
            model_type="hist_gradient_boosting",
            primary_model=model
        )

    elif name == "HistGB_Large":

        model = create_histgb_large()

        model.fit(
            X,
            y
        )

        return PressureModelBundle(
            model_type="hist_gradient_boosting",
            primary_model=model
        )

    elif name == "Seasonal_Ridge_HGB_Residual":

        return fit_residual_bundle(
            X,
            y,
            groups
        )

    else:

        raise ValueError(
            f"Unknown candidate model: {name}"
        )


# ============================================================
# VALIDATION COMPARISON
# ============================================================

def compare_models(
    X_fit,
    y_fit,
    groups_fit,
    X_validation,
    y_validation,
    validation_raw
):

    candidates = [
        "Seasonal_Ridge",
        "HistGB_Small",
        "HistGB_Large",
        "Seasonal_Ridge_HGB_Residual",
    ]

    results = []
    fitted_models = {}

    for name in candidates:

        model = fit_candidate(
            name,
            X_fit,
            y_fit,
            groups_fit
        )

        prediction = model.predict(
            validation_raw
        )

        metrics = calculate_metrics(
            y_validation,
            prediction
        )

        results.append({
            "Model": name,
            **metrics
        })

        fitted_models[name] = model

        print(
            f"\n{name} validation results:"
        )

        print(f"MAE:  {metrics['MAE']:.4f} Pa")
        print(f"RMSE: {metrics['RMSE']:.4f} Pa")
        print(f"R2:   {metrics['R2']:.5f}")
        print(f"Bias: {metrics['Bias']:.4f} Pa")

    comparison = pd.DataFrame(
        results
    ).sort_values(
        "MAE"
    ).reset_index(drop=True)

    return comparison, fitted_models


# ============================================================
# SAVE TEST RESULTS
# ============================================================

def save_test_results(
    df_test,
    y_test,
    predictions,
    selected_name
):

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    print("\nFINAL TEST RESULTS")
    print("=" * 65)

    print(f"Selected model: {selected_name}")

    for name, value in metrics.items():

        print(f"{name}: {value:.6f}")

    # Save individual predictions.
    prediction_df = pd.DataFrame({
        "sol": df_test["sol"].to_numpy(),
        "local_solar_seconds": (
            df_test["local_solar_seconds"].to_numpy()
        ),
        "solar_longitude": (
            df_test["solar_longitude"].to_numpy()
        ),
        "actual_pressure": np.asarray(y_test),
        "predicted_pressure": np.asarray(predictions),
    })

    prediction_df["error"] = (
        prediction_df["predicted_pressure"]
        - prediction_df["actual_pressure"]
    )

    prediction_df["absolute_error"] = abs(
        prediction_df["error"]
    )

    prediction_path = (
        RESULT_DIR /
        "improved_pressure_test_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    # Calculate performance for each Sol.
    per_sol = (
        prediction_df.groupby("sol")
        .apply(
            lambda group: pd.Series({
                "Records": len(group),
                "MAE": group["absolute_error"].mean(),
                "RMSE": np.sqrt(
                    np.mean(group["error"] ** 2)
                ),
                "Mean_Actual_Pressure": (
                    group["actual_pressure"].mean()
                ),
                "Mean_Predicted_Pressure": (
                    group["predicted_pressure"].mean()
                ),
            }),
            include_groups=False
        )
        .reset_index()
    )

    per_sol_path = (
        RESULT_DIR /
        "improved_pressure_per_sol_results.csv"
    )

    per_sol.to_csv(
        per_sol_path,
        index=False
    )

    metrics_path = (
        RESULT_DIR /
        "improved_pressure_test_metrics.csv"
    )

    pd.DataFrame([{
        "Selected_Model": selected_name,
        **metrics
    }]).to_csv(
        metrics_path,
        index=False
    )

    print("\nSaved test results:")
    print(prediction_path)
    print(per_sol_path)
    print(metrics_path)

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("IMPROVED MARS ATMOSPHERIC PRESSURE MODEL TRAINING")
    print("=" * 75)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    df = load_dataset()

    # Generate improved seasonal and daily features.
    print("\nGenerating harmonic pressure features...")

    X_all = build_pressure_features(df)

    y_all = df["pressure"].to_numpy(
        dtype=float
    )

    sols = df["sol"].to_numpy()

    fit_mask = (
        (sols >= TRAIN_START_SOL)
        &
        (sols <= FIT_END_SOL)
    )

    validation_mask = (
        (sols >= VALIDATION_START_SOL)
        &
        (sols <= VALIDATION_END_SOL)
    )

    training_mask = (
        (sols >= TRAIN_START_SOL)
        &
        (sols <= TRAIN_END_SOL)
    )

    test_mask = (
        (sols >= TEST_START_SOL)
        &
        (sols <= TEST_END_SOL)
    )

    if not (
        fit_mask.any()
        and validation_mask.any()
        and training_mask.any()
        and test_mask.any()
    ):

        raise ValueError(
            "One or more required Sol ranges contain no records. "
            "Check the dataset Sol range and split settings."
        )

    # --------------------------------------------------------
    # TRAINING AND VALIDATION DATA
    # --------------------------------------------------------

    X_fit = X_all.loc[fit_mask].reset_index(drop=True)

    y_fit = y_all[fit_mask]

    groups_fit = sols[fit_mask]

    X_validation = X_all.loc[
        validation_mask
    ].reset_index(drop=True)

    y_validation = y_all[validation_mask]

    df_validation = df.loc[
        validation_mask
    ].reset_index(drop=True)

    # --------------------------------------------------------
    # PRINT SPLIT INFORMATION
    # --------------------------------------------------------

    print("\nDATASET SPLIT")
    print("=" * 65)

    print(
        f"Model fitting: "
        f"Sol {TRAIN_START_SOL} - {FIT_END_SOL}"
    )

    print(
        f"Validation: "
        f"Sol {VALIDATION_START_SOL} - "
        f"{VALIDATION_END_SOL}"
    )

    print(
        f"Final training: "
        f"Sol {TRAIN_START_SOL} - {TRAIN_END_SOL}"
    )

    print(
        f"Testing: "
        f"Sol {TEST_START_SOL} - {TEST_END_SOL}"
    )

    print(f"\nFitting records: {len(y_fit):,}")
    print(f"Validation records: {len(y_validation):,}")
    print(f"Test records: {test_mask.sum():,}")

    print(
        f"\nEngineered features: {X_all.shape[1]}"
    )

    # --------------------------------------------------------
    # COMPARE NEW MODELS
    # --------------------------------------------------------

    comparison, fitted_models = compare_models(
        X_fit,
        y_fit,
        groups_fit,
        X_validation,
        y_validation,
        df_validation[BASE_FEATURES]
    )

    print("\nVALIDATION MODEL COMPARISON")
    print("=" * 75)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )

    comparison_path = (
        RESULT_DIR /
        "improved_pressure_validation_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    # --------------------------------------------------------
    # SELECT MODEL USING VALIDATION MAE
    # --------------------------------------------------------

    selected_name = str(
        comparison.iloc[0]["Model"]
    )

    print("\nSELECTED MODEL")
    print("=" * 65)
    print(selected_name)

    # --------------------------------------------------------
    # LOAD OLD MODEL FOR TEST-SET COMPARISON
    # --------------------------------------------------------

    old_model = None

    if MODEL_PATH.exists():

        print(
            "\nExisting pressure model found. "
            "Loading it for comparison."
        )

        try:

            old_model = joblib.load(
                MODEL_PATH
            )

            print("Existing pressure model loaded.")

        except Exception as error:

            print(
                "Could not load existing model:",
                error
            )

            old_model = None

    # --------------------------------------------------------
    # RETRAIN SELECTED MODEL ON FULL ORIGINAL TRAINING RANGE
    # --------------------------------------------------------

    print("\nRetraining selected model on the full training range...")

    X_training = X_all.loc[
        training_mask
    ].reset_index(drop=True)

    y_training = y_all[training_mask]

    groups_training = sols[training_mask]

    final_model = fit_candidate(
        selected_name,
        X_training,
        y_training,
        groups_training
    )

    print("\nFinal pressure model trained.")

    # --------------------------------------------------------
    # EVALUATE ON UNTOUCHED TEST DATA
    # --------------------------------------------------------

    X_test_raw = df.loc[
        test_mask,
        BASE_FEATURES
    ].reset_index(drop=True)

    y_test = y_all[test_mask]

    df_test = df.loc[
        test_mask
    ].reset_index(drop=True)

    print("\nPredicting test pressure...")

    test_predictions = final_model.predict(
        X_test_raw
    )

    new_metrics = save_test_results(
        df_test,
        y_test,
        test_predictions,
        selected_name
    )

    # --------------------------------------------------------
    # COMPARE OLD MODEL ON THE SAME TEST SET
    # --------------------------------------------------------

    old_metrics = None

    if old_model is not None:

        print("\nEXISTING MODEL TEST COMPARISON")
        print("=" * 65)

        try:

            old_predictions = old_model.predict(
                X_test_raw
            )

            old_metrics = calculate_metrics(
                y_test,
                old_predictions
            )

            print(
                f"Old model MAE: "
                f"{old_metrics['MAE']:.5f} Pa"
            )

            print(
                f"New model MAE: "
                f"{new_metrics['MAE']:.5f} Pa"
            )

            print(
                f"Old model RMSE: "
                f"{old_metrics['RMSE']:.5f} Pa"
            )

            print(
                f"New model RMSE: "
                f"{new_metrics['RMSE']:.5f} Pa"
            )

            print(
                f"Old model R2: "
                f"{old_metrics['R2']:.5f}"
            )

            print(
                f"New model R2: "
                f"{new_metrics['R2']:.5f}"
            )

            old_comparison_path = (
                RESULT_DIR /
                "old_vs_improved_pressure_test.csv"
            )

            pd.DataFrame([
                {
                    "Model": "Existing",
                    **old_metrics
                },
                {
                    "Model": "Improved",
                    **new_metrics
                }
            ]).to_csv(
                old_comparison_path,
                index=False
            )

        except Exception as error:

            print(
                "Could not evaluate existing pressure model:",
                error
            )

    # --------------------------------------------------------
    # BACK UP OLD MODEL BEFORE REPLACEMENT
    # --------------------------------------------------------

    if MODEL_PATH.exists():

        if not PREVIOUS_MODEL_BACKUP.exists():

            shutil.copy2(
                MODEL_PATH,
                PREVIOUS_MODEL_BACKUP
            )

            print(
                "\nPrevious model backup saved:",
                PREVIOUS_MODEL_BACKUP
            )

    # --------------------------------------------------------
    # SAVE IMPROVED PRESSURE MODEL
    # --------------------------------------------------------

    print("\nSaving improved pressure model...")

    joblib.dump(
        final_model,
        MODEL_PATH,
        compress=3
    )

    # --------------------------------------------------------
    # SAVE CONFIGURATION
    # --------------------------------------------------------

    config = {
        "model_name": selected_name,
        "target": "pressure",

        "input_features": BASE_FEATURES,

        "engineered_features": list(
            X_all.columns
        ),

        "raw_sol_feature_used": False,

        "mars_sol_seconds": 88775.244,

        "training_sol_range": [
            TRAIN_START_SOL,
            TRAIN_END_SOL
        ],

        "validation_sol_range": [
            VALIDATION_START_SOL,
            VALIDATION_END_SOL
        ],

        "test_sol_range": [
            TEST_START_SOL,
            TEST_END_SOL
        ],

        "training_records": int(
            training_mask.sum()
        ),

        "validation_records": int(
            validation_mask.sum()
        ),

        "test_records": int(
            test_mask.sum()
        ),

        "validation_comparison": (
            comparison.to_dict(orient="records")
        ),

        "test_metrics": new_metrics,

        "old_model_test_metrics": old_metrics,

        "model_path": str(MODEL_PATH),

        "dataset_path": str(DATASET_PATH),
    }

    with open(
        CONFIG_PATH,
        "w"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n")
    print("=" * 75)
    print("IMPROVED PRESSURE MODEL TRAINING COMPLETED")
    print("=" * 75)

    print(f"Selected model: {selected_name}")

    print("\nFINAL TEST PERFORMANCE")

    print(f"MAE:  {new_metrics['MAE']:.5f} Pa")
    print(f"RMSE: {new_metrics['RMSE']:.5f} Pa")
    print(f"R2:   {new_metrics['R2']:.5f}")
    print(f"Bias: {new_metrics['Bias']:.5f} Pa")

    print("\nSAVED FILES")

    print(f"Model: {MODEL_PATH}")
    print(f"Configuration: {CONFIG_PATH}")

    print(f"Validation comparison: {comparison_path}")

    print(
        "\nThe original REMS dataset was not modified."
    )

    print(
        "The temperature and humidity models were not modified."
    )

    print("=" * 75)


if __name__ == "__main__":
    main()
