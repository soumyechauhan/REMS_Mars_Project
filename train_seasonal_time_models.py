from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# PATHS
# --------------------------------------------------

INPUT_FILE = Path("data/forecasting/REMS_Minute_Seasonal.csv")

MODEL_DIR = Path("models/seasonal_time")
RESULT_DIR = Path("results/seasonal_time")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TARGETS = {
    "ambient_temperature": "Ambient Temperature",
    "pressure": "Pressure",
    "relative_humidity": "Relative Humidity",
}

TRAIN_MIN_SOL = 3903
TRAIN_MAX_SOL = 4109

VAL_MIN_SOL = 4110
VAL_MAX_SOL = 4154

TEST_MIN_SOL = 4155
TEST_MAX_SOL = 4199

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading seasonal dataset...")

df = pd.read_csv(INPUT_FILE)

print("Original rows:", len(df))
print("Original Sols:", df["sol"].nunique())


# --------------------------------------------------
# REMOVE MIXED-SOL MINUTES
# --------------------------------------------------

df = df[df["mixed_sol_minute"] == False].copy()

print("Rows after removing mixed-Sol minutes:", len(df))


# --------------------------------------------------
# CREATE MODEL FEATURES
# --------------------------------------------------

# Convert local solar time into a cyclical representation.
# This avoids treating midnight and the end of the day
# as completely different times.

time_fraction = (
    df["local_solar_seconds"].astype(float) / 86400.0
)

df["time_sin"] = np.sin(2 * np.pi * time_fraction)
df["time_cos"] = np.cos(2 * np.pi * time_fraction)

# Encode season.
df["season_encoded"] = df["mars_season"].map({
    "Summer": 0,
    "Autumn": 1
})

FEATURES = [
    "time_sin",
    "time_cos",
    "solar_longitude",
    "season_encoded",
]

if df[FEATURES].isna().any().any():
    raise ValueError("Missing values found in model features.")

if not set(df["mars_season"].unique()).issubset({"Summer", "Autumn"}):
    raise ValueError("Unexpected season found in dataset.")


# --------------------------------------------------
# CHRONOLOGICAL SOL SPLIT
# --------------------------------------------------

train_df = df[
    df["sol"].between(TRAIN_MIN_SOL, TRAIN_MAX_SOL)
].copy()

val_df = df[
    df["sol"].between(VAL_MIN_SOL, VAL_MAX_SOL)
].copy()

test_df = df[
    df["sol"].between(TEST_MIN_SOL, TEST_MAX_SOL)
].copy()

print("\nCHRONOLOGICAL SPLIT")
print("-------------------")

for name, part in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df),
]:
    print(
        f"{name:12s}: "
        f"{len(part):7d} rows | "
        f"{part['sol'].nunique():3d} Sols | "
        f"{part['sol'].min()}–{part['sol'].max()}"
    )

# Verify that the splits do not share Sols.
assert set(train_df["sol"]).isdisjoint(set(val_df["sol"]))
assert set(train_df["sol"]).isdisjoint(set(test_df["sol"]))
assert set(val_df["sol"]).isdisjoint(set(test_df["sol"]))


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

results = []

for target, display_name in TARGETS.items():

    print("\n" + "=" * 65)
    print("TARGET:", display_name)
    print("=" * 65)

    # Use only actual target measurements.
    target_train = train_df.dropna(subset=[target]).copy()
    target_val = val_df.dropna(subset=[target]).copy()
    target_test = test_df.dropna(subset=[target]).copy()

    print("Training observations:", len(target_train))
    print("Validation observations:", len(target_val))
    print("Testing observations:", len(target_test))

    if len(target_train) == 0 or len(target_test) == 0:
        print("Skipping: insufficient observations.")
        continue

    X_train = target_train[FEATURES]
    y_train = target_train[target]

    X_val = target_val[FEATURES]
    y_val = target_val[target]

    X_test = target_test[FEATURES]
    y_test = target_test[target]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=5,
        max_features=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    # Validation predictions
    if len(X_val) > 0:
        val_predictions = model.predict(X_val)

        val_mae = mean_absolute_error(y_val, val_predictions)
        val_rmse = np.sqrt(mean_squared_error(y_val, val_predictions))
        val_r2 = r2_score(y_val, val_predictions)

        print("\nVALIDATION RESULTS")
        print("MAE: ", round(val_mae, 4))
        print("RMSE:", round(val_rmse, 4))
        print("R2:  ", round(val_r2, 4))
    else:
        val_mae = val_rmse = val_r2 = np.nan

    # Test predictions
    test_predictions = model.predict(X_test)

    test_mae = mean_absolute_error(y_test, test_predictions)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
    test_r2 = r2_score(y_test, test_predictions)

    print("\nUNSEEN TEST SOL RESULTS")
    print("MAE: ", round(test_mae, 4))
    print("RMSE:", round(test_rmse, 4))
    print("R2:  ", round(test_r2, 4))

    # Save the model separately from existing forecasting models.
    model_path = MODEL_DIR / f"{target}_seasonal_time_rf.joblib"
    joblib.dump(model, model_path)

    print("\nSaved model:", model_path)

    # Save predictions alongside actual measurements.
    prediction_output = target_test[
        ["sol", "mars_season", "solar_longitude",
         "local_solar_hour", "local_solar_minute", target]
    ].copy()

    prediction_output["predicted_" + target] = test_predictions
    prediction_output["absolute_error"] = np.abs(
        prediction_output[target] - test_predictions
    )

    prediction_path = RESULT_DIR / f"{target}_test_predictions.csv"
    prediction_output.to_csv(prediction_path, index=False)

    results.append({
        "Parameter": display_name,
        "Train_Observations": len(target_train),
        "Validation_Observations": len(target_val),
        "Test_Observations": len(target_test),
        "Validation_MAE": val_mae,
        "Validation_RMSE": val_rmse,
        "Validation_R2": val_r2,
        "Test_MAE": test_mae,
        "Test_RMSE": test_rmse,
        "Test_R2": test_r2,
    })


# --------------------------------------------------
# SAVE SUMMARY
# --------------------------------------------------

results_df = pd.DataFrame(results)

summary_path = RESULT_DIR / "seasonal_time_model_results.csv"
results_df.to_csv(summary_path, index=False)

print("\n" + "=" * 65)
print("FINAL SEASONAL-TIME MODEL RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nResults saved:", summary_path)
print("\nTraining completed.")
