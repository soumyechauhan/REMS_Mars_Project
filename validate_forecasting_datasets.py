import pandas as pd
from pathlib import Path

folder = Path("data/forecasting/models")

files = [
    "ambient_temperature_forecast_60min.csv",
    "pressure_forecast_60min.csv",
    "relative_humidity_forecast_60min.csv"
]

for filename in files:
    path = folder / filename

    print("\n" + "=" * 75)
    print(filename)
    print("=" * 75)

    df = pd.read_csv(path)

    print("\nShape:", df.shape)

    print("\nColumns:")
    for col in df.columns:
        print(col)

    print("\nMissing values in predictors:")
    excluded = [
        "forecast_origin_timestamp",
        "target_timestamp",
        "minute_id",
        "sol",
        "split",
        "target"
    ]

    features = [c for c in df.columns if c not in excluded]

    missing = df[features].isna().sum()
    percentage = (missing / len(df) * 100).round(2)

    report = pd.DataFrame({
        "missing_values": missing,
        "missing_percentage": percentage
    })

    print(report[report["missing_values"] > 0].to_string())

    print("\nSplit distribution:")
    print(df["split"].value_counts())

    print("\nTarget statistics:")
    print(df["target"].describe())

    print("\nTimestamp difference:")
    print(
        (df["target_timestamp"] - df["forecast_origin_timestamp"])
        .describe()
    )

print("\nVALIDATION AUDIT COMPLETE")
