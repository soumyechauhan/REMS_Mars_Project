import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR = Path("data/forecasting/models")
MODEL_DIR = Path("models/random_forest")
REPORT_DIR = Path("results/random_forest")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "ambient_temperature",
    "pressure",
    "relative_humidity"
]

EXCLUDED_COLUMNS = {
    "forecast_origin_timestamp",
    "target_timestamp",
    "minute_id",
    "sol",
    "split",
    "target"
}

def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }

all_results = []

for target_name in TARGETS:

    print("\n" + "=" * 75)
    print("TRAINING:", target_name.upper())
    print("=" * 75)

    file_path = DATA_DIR / f"{target_name}_forecast_60min.csv"
    df = pd.read_csv(file_path)

    feature_columns = [
        col for col in df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    X = df[feature_columns]
    y = df["target"]

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "validation"
    test_mask = df["split"] == "test"

    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_val, y_val = X.loc[val_mask], y.loc[val_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))
    print("Number of features:", len(feature_columns))

    # Imputation is fitted only on training data.
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("random_forest", RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=42,
            n_jobs=-1
        ))
    ])

    print("\nFitting model...")
    model.fit(X_train, y_train)

    # Validation evaluation
    val_predictions = model.predict(X_val)
    val_metrics = calculate_metrics(y_val, val_predictions)

    # Test evaluation
    test_predictions = model.predict(X_test)
    test_metrics = calculate_metrics(y_test, test_predictions)

    # Persistence baseline: predict the current target measurement.
    persistence_column = f"{target_name}_lag_0"

    persistence_predictions = X_test[persistence_column].copy()
    persistence_predictions = persistence_predictions.fillna(
        X_train[persistence_column].median()
    )

    baseline_metrics = calculate_metrics(
        y_test, persistence_predictions
    )

    print("\nVALIDATION RESULTS")
    for metric, value in val_metrics.items():
        print(f"{metric}: {value:.6f}")

    print("\nTEST RESULTS")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.6f}")

    print("\nPERSISTENCE BASELINE (TEST)")
    for metric, value in baseline_metrics.items():
        print(f"{metric}: {value:.6f}")

    # Save trained model and feature names.
    model_path = MODEL_DIR / f"{target_name}_random_forest.joblib"
    joblib.dump({
        "model": model,
        "feature_columns": feature_columns,
        "target": target_name,
        "forecast_horizon_minutes": 60
    }, model_path)

    # Save test predictions for later analysis.
    prediction_output = pd.DataFrame({
        "actual": y_test.values,
        "random_forest_prediction": test_predictions,
        "persistence_prediction": persistence_predictions.values
    })

    prediction_output.to_csv(
        REPORT_DIR / f"{target_name}_test_predictions.csv",
        index=False
    )

    all_results.append({
        "target": target_name,
        "validation_MAE": val_metrics["MAE"],
        "validation_RMSE": val_metrics["RMSE"],
        "validation_R2": val_metrics["R2"],
        "test_MAE": test_metrics["MAE"],
        "test_RMSE": test_metrics["RMSE"],
        "test_R2": test_metrics["R2"],
        "baseline_test_MAE": baseline_metrics["MAE"],
        "baseline_test_RMSE": baseline_metrics["RMSE"],
        "baseline_test_R2": baseline_metrics["R2"]
    })

    print("\nSaved model:", model_path)

results_df = pd.DataFrame(all_results)
results_path = REPORT_DIR / "random_forest_comparison.csv"
results_df.to_csv(results_path, index=False)

print("\n" + "=" * 75)
print("ALL THREE MODELS TRAINED")
print("=" * 75)
print(results_df.to_string(index=False))
print("\nComparison report:", results_path)
print("Models directory:", MODEL_DIR)
print("Results directory:", REPORT_DIR)
