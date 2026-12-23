import pandas as pd
from pathlib import Path

folder = Path("data/forecasting/models")

files = [
    "ambient_temperature_forecast_60min.csv",
    "pressure_forecast_60min.csv",
    "relative_humidity_forecast_60min.csv"
]

lags = [0, 1, 5, 15, 30, 60]

for filename in files:
    df = pd.read_csv(folder / filename)

    excluded = {
        "forecast_origin_timestamp",
        "target_timestamp",
        "minute_id",
        "sol",
        "split",
        "target"
    }

    features = [c for c in df.columns if c not in excluded]

    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)

    print("\nMissingness by lag:")

    for lag in lags:
        cols = [
            c for c in features
            if f"_lag_{lag}" in c
        ]

        if not cols:
            continue

        missing = df[cols].isna().sum().sum()
        total = len(df) * len(cols)
        pct = 100 * missing / total

        print(
            f"Lag {lag:2d} min: "
            f"{missing:,}/{total:,} missing ({pct:.2f}%)"
        )

    print("\nSamples with all features available:")

    for max_lag in [15, 30, 60]:
        cols = [
            c for c in features
            if any(f"_lag_{lag}" in c for lag in lags if lag <= max_lag)
        ]

        complete = df[cols].notna().all(axis=1).sum()

        print(
            f"Through {max_lag:2d} min: "
            f"{complete:,}/{len(df):,} "
            f"({complete / len(df) * 100:.2f}%)"
        )

print("\nDIAGNOSTIC COMPLETE")
