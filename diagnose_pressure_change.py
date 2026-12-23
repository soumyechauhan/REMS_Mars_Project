import pandas as pd
import numpy as np

path = "data/forecasting/models/pressure_forecast_60min.csv"
df = pd.read_csv(path)

df["pressure_change_60min"] = (
    df["target"] - df["pressure_lag_0"]
)

print("\n" + "=" * 70)
print("PRESSURE CHANGE DISTRIBUTION")
print("=" * 70)

for split in ["train", "validation", "test"]:
    subset = df[df["split"] == split]

    print(f"\n{split.upper()}")
    print(subset["pressure_change_60min"].describe().to_string())

print("\n" + "=" * 70)
print("PRESSURE CHANGE BY SOL")
print("=" * 70)

by_sol = df.groupby(["split", "sol"]).agg(
    samples=("pressure_change_60min", "size"),
    mean_change=("pressure_change_60min", "mean"),
    median_change=("pressure_change_60min", "median"),
    std_change=("pressure_change_60min", "std")
).reset_index()

for split in ["train", "validation", "test"]:
    print(f"\n{split.upper()}")
    print(
        by_sol[by_sol["split"] == split]
        .head(10)
        .to_string(index=False)
    )

    print("\nLast 10 Sols:")
    print(
        by_sol[by_sol["split"] == split]
        .tail(10)
        .to_string(index=False)
    )

print("\n" + "=" * 70)
print("MISSING CURRENT PRESSURE")
print("=" * 70)

print(
    df.groupby("split")["pressure_lag_0"]
    .apply(lambda x: x.isna().sum())
)

print("\nPRESSURE CHANGE DIAGNOSTICS COMPLETE")
