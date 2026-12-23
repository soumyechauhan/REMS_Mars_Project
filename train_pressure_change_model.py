import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = Path(
    "data/forecasting/models/pressure_forecast_60min.csv"
)

MODEL_DIR = Path("models/random_forest")
RESULT_DIR = Path("results/random_forest")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

EXCLUDED_COLUMNS = {
    "forecast_origin_timestamp",
    "target_timestamp",
    "minute_id",
    "sol",
    "split",
    "target"
}

feature_columns = [
    col for col in df.columns
    if col not in EXCLUDED_COLUMNS
]

# Predict the change rather than absolute future pressure.
df["pressure_change_target"] = (
    df["target"] - df["pressure_lag_0"]
)

X = df[feature_columns]
y = df["pressure_change_target"]

train_mask = df["split"] == "train"
val_mask = df["split"] == "validation"
test_mask = df["split"] == "test"

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_val = X.loc[val_mask]
y_val = y.loc[val_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

current_pressure_val = df.loc[val_mask, "pressure_lag_0"]
current_pressure_test = df.loc[test_mask, "pressure_lag_0"]

actual_pressure_val = df.loc[val_mask, "target"]
actual_pressure_test = df.loc[test_mask, "target"]

print("=" * 70)
print("PRESSURE CHANGE RANDOM FOREST")
print("=" * 70)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))
print("Features:", len(feature_columns))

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

print("\nTraining pressure-change model...")
model.fit(X_train, y_train)

# Predict pressure changes.
val_change_pred = model.predict(X_val)
test_change_pred = model.predict(X_test)

# Reconstruct absolute pressure.
val_pressure_pred = current_pressure_val.to_numpy() + val_change_pred
test_pressure_pred = current_pressure_test.to_numpy() + test_change_pred

def metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }

# Validation results.
val_results = metrics(actual_pressure_val, val_pressure_pred)

# Test results.
test_results = metrics(actual_pressure_test, test_pressure_pred)

# Persistence baseline: zero predicted pressure change.
baseline_val = metrics(
    actual_pressure_val,
    current_pressure_val
)

baseline_test = metrics(
    actual_pressure_test,
    current_pressure_test
)

print("\nVALIDATION RESULTS - RECONSTRUCTED PRESSURE")
for name, value in val_results.items():
    print(f"{name}: {value:.6f}")

print("\nTEST RESULTS - RECONSTRUCTED PRESSURE")
for name, value in test_results.items():
    print(f"{name}: {value:.6f}")

print("\nPERSISTENCE BASELINE - TEST")
for name, value in baseline_test.items():
    print(f"{name}: {value:.6f}")

print("\nPRESSURE CHANGE PREDICTION - TEST")
print(
    "Change MAE:",
    f"{mean_absolute_error(y_test, test_change_pred):.6f}"
)

# Save model.
model_path = MODEL_DIR / "pressure_change_random_forest.joblib"

joblib.dump({
    "model": model,
    "feature_columns": feature_columns,
    "target": "pressure_change_60min",
    "forecast_horizon_minutes": 60
}, model_path)

# Save predictions.
predictions = pd.DataFrame({
    "actual_pressure": actual_pressure_test.to_numpy(),
    "current_pressure": current_pressure_test.to_numpy(),
    "actual_pressure_change": y_test.to_numpy(),
    "predicted_pressure_change": test_change_pred,
    "predicted_future_pressure": test_pressure_pred,
    "persistence_prediction": current_pressure_test.to_numpy()
})

predictions.to_csv(
    RESULT_DIR / "pressure_change_test_predictions.csv",
    index=False
)

# Save metrics.
comparison = pd.DataFrame([
    {"model": "Pressure-change Random Forest", **test_results},
    {"model": "Persistence baseline", **baseline_test}
])

comparison.to_csv(
    RESULT_DIR / "pressure_change_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("PRESSURE CHANGE MODEL COMPLETE")
print("=" * 70)

print("Saved model:", model_path)
print("Saved predictions:",
      RESULT_DIR / "pressure_change_test_predictions.csv")
print("Saved comparison:",
      RESULT_DIR / "pressure_change_comparison.csv")

print("\nTEST COMPARISON")
print(comparison.to_string(index=False))
