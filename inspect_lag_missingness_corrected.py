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

    metadata = {
        "forecast_origin_timestamp",
        "target_timestamp",
        "minute_id",
        "sol",
        "split",
        "target"
    }

    features = [c for c in df.columns if c not in metadata]

    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)

    for lag in lags:
        suffix = f"_lag_{lag}"
        cols = [c for c in features if c.endswith(suffix)]

        if not cols:
            continue

        missing = df[cols].isna().sum().sum()
        total = len(df) * len(cols)

        print(
            f"Lag {lag:2d}: "
            f"{missing:,}/{total:,} missing "
            f"({100 * missing / total:.2f}%)"
        )

    print("\nComplete samples using selected lags:")

    for selected_lags in [
        [0],
        [0, 1],
        [0, 1, 5],
        [0, 1, 5, 15],
        [0, 1, 5, 15, 30],
        [0, 1, 5, 15, 30, 60]
    ]:
        cols = [
            c for c in features
            if any(c.endswith(f"_lag_{lag}") for lag in selected_lags)
        ]

        complete = df[cols].notna().all(axis=1).sum()

        print(
            f"Lags {selected_lags}: "
            f"{complete:,}/{len(df):,} "
            f"({100 * complete / len(df):.2f}%)"
        )

print("\nCORRECTED DIAGNOSTIC COMPLETE")
