import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score

data_path = Path(
    "data/forecasting/models/pressure_forecast_60min.csv"
)

prediction_path = Path(
    "results/random_forest/pressure_test_predictions.csv"
)

df = pd.read_csv(data_path)
pred = pd.read_csv(prediction_path)

print("\n" + "=" * 75)
print("PRESSURE TARGET DISTRIBUTION")
print("=" * 75)

for split in ["train", "validation", "test"]:
    subset = df[df["split"] == split]
    print(f"\n{split.upper()}")
    print(subset["target"].describe().to_string())

print("\n" + "=" * 75)
print("PRESSURE CURRENT VALUE (LAG 0)")
print("=" * 75)

for split in ["train", "validation", "test"]:
    subset = df[df["split"] == split]
    print(f"\n{split.upper()}")
    print(subset["pressure_lag_0"].describe().to_string())

print("\n" + "=" * 75)
print("TARGET VS CURRENT PRESSURE CORRELATION")
print("=" * 75)

for split in ["train", "validation", "test"]:
    subset = df[df["split"] == split]
    print(
        split,
        subset[["target", "pressure_lag_0"]].corr().iloc[0, 1]
    )

test = df[df["split"] == "test"].copy()
test["actual"] = pred["actual"].values
test["prediction"] = pred["random_forest_prediction"].values
test["baseline"] = pred["persistence_prediction"].values

test["absolute_error"] = abs(
    test["actual"] - test["prediction"]
)

test["baseline_error"] = abs(
    test["actual"] - test["baseline"]
)

print("\n" + "=" * 75)
print("TEST ERROR BY SOL")
print("=" * 75)

by_sol = test.groupby("sol").agg(
    samples=("actual", "size"),
    actual_mean=("actual", "mean"),
    actual_std=("actual", "std"),
    model_MAE=("absolute_error", "mean"),
    baseline_MAE=("baseline_error", "mean")
)

print(by_sol.sort_values("model_MAE", ascending=False).head(20).to_string())

print("\n" + "=" * 75)
print("LARGEST MODEL ERRORS")
print("=" * 75)

print(
    test.nlargest(20, "absolute_error")[
        ["sol", "forecast_origin_timestamp",
         "target_timestamp", "actual", "prediction",
         "baseline", "absolute_error"]
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("PRESSURE DIAGNOSTICS COMPLETE")
print("=" * 75)
