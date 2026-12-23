import numpy as np
import pandas as pd

from pathlib import Path

PROJECT_DIR = Path.home() / "REMS_Mars_Project"

PER_SOL_PATH = (
    PROJECT_DIR /
    "results/atmospheric/improved_pressure_per_sol_results.csv"
)

PREDICTIONS_PATH = (
    PROJECT_DIR /
    "results/atmospheric/improved_pressure_test_predictions.csv"
)

OUTPUT_DIR = PROJECT_DIR / "results/atmospheric"

MARS_SOL_SECONDS = 88775.244


def main():

    print("=" * 80)
    print("IMPROVED PRESSURE MODEL - BIAS DIAGNOSTICS")
    print("=" * 80)

    per_sol = pd.read_csv(PER_SOL_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)

    # --------------------------------------------------------
    # PER-SOL BIAS
    # --------------------------------------------------------

    per_sol["Bias"] = (
        per_sol["Mean_Predicted_Pressure"]
        - per_sol["Mean_Actual_Pressure"]
    )

    positive = (per_sol["Bias"] > 0).sum()
    negative = (per_sol["Bias"] < 0).sum()

    print("\n1. POSITIVE AND NEGATIVE BIAS")
    print("-" * 80)

    print(f"Total Sols: {len(per_sol)}")
    print(f"Overprediction Sols: {positive}")
    print(f"Underprediction Sols: {negative}")

    print(
        f"Percentage overprediction: "
        f"{positive / len(per_sol) * 100:.2f}%"
    )

    # --------------------------------------------------------
    # WORST AND BEST SOLS
    # --------------------------------------------------------

    print("\n2. WORST 15 SOLS BY MAE")
    print("-" * 80)

    print(
        per_sol.sort_values(
            "MAE",
            ascending=False
        ).head(15).to_string(index=False)
    )

    print("\n3. SOLS WITH HIGHEST POSITIVE BIAS")
    print("-" * 80)

    print(
        per_sol.sort_values(
            "Bias",
            ascending=False
        ).head(15).to_string(index=False)
    )

    print("\n4. SOLS WITH NEGATIVE BIAS")
    print("-" * 80)

    print(
        per_sol.sort_values(
            "Bias"
        ).head(15).to_string(index=False)
    )

    # --------------------------------------------------------
    # TIME-BASED BIAS
    # --------------------------------------------------------

    predictions["hour"] = (
        predictions["local_solar_seconds"]
        / MARS_SOL_SECONDS
        * 24
    )

    predictions["hour_group"] = (
        predictions["hour"]
        .floordiv(3)
        .astype(int)
        .clip(upper=7)
    )

    time_results = (
        predictions.groupby("hour_group")
        .agg(
            Records=("error", "size"),
            MAE=("absolute_error", "mean"),
            RMSE=("error", lambda x: np.sqrt(np.mean(x ** 2))),
            Bias=("error", "mean"),
            Actual_Mean=("actual_pressure", "mean"),
            Predicted_Mean=("predicted_pressure", "mean")
        )
        .reset_index()
    )

    time_results["LMST_Range"] = (
        time_results["hour_group"].apply(
            lambda x: f"{x * 3:02d}:00-{(x + 1) * 3:02d}:00"
        )
    )

    print("\n5. PRESSURE ERRORS BY LOCAL SOLAR TIME")
    print("-" * 80)

    print(
        time_results[
            [
                "LMST_Range",
                "Records",
                "MAE",
                "RMSE",
                "Bias"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # SEASONAL BIAS
    # --------------------------------------------------------

    predictions["Ls_Group"] = pd.cut(
        predictions["solar_longitude"],
        bins=np.arange(0, 391, 30),
        right=False,
        include_lowest=True
    )

    seasonal_results = (
        predictions.groupby(
            "Ls_Group",
            observed=False
        )
        .agg(
            Records=("error", "size"),
            MAE=("absolute_error", "mean"),
            RMSE=("error", lambda x: np.sqrt(np.mean(x ** 2))),
            Bias=("error", "mean"),
            Actual_Mean=("actual_pressure", "mean"),
            Predicted_Mean=("predicted_pressure", "mean")
        )
        .reset_index()
    )

    print("\n6. PRESSURE ERRORS BY SOLAR LONGITUDE")
    print("-" * 80)

    print(
        seasonal_results.to_string(index=False)
    )

    # --------------------------------------------------------
    # BIAS ACROSS SOLS
    # --------------------------------------------------------

    per_sol["Sol_Group"] = pd.cut(
        per_sol["sol"],
        bins=8
    )

    trend_results = (
        per_sol.groupby(
            "Sol_Group",
            observed=False
        )
        .agg(
            Sols=("sol", "count"),
            MAE=("MAE", "mean"),
            RMSE=("RMSE", "mean"),
            Bias=("Bias", "mean"),
            Actual_Mean=("Mean_Actual_Pressure", "mean"),
            Predicted_Mean=("Mean_Predicted_Pressure", "mean")
        )
        .reset_index()
    )

    print("\n7. PRESSURE BIAS ACROSS THE TEST PERIOD")
    print("-" * 80)

    print(
        trend_results.to_string(index=False)
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    time_results.to_csv(
        OUTPUT_DIR / "pressure_bias_by_local_time.csv",
        index=False
    )

    seasonal_results.to_csv(
        OUTPUT_DIR / "pressure_bias_by_solar_longitude.csv",
        index=False
    )

    trend_results.to_csv(
        OUTPUT_DIR / "pressure_bias_across_sols.csv",
        index=False
    )

    print("\nDIAGNOSTIC FILES SAVED")
    print("-" * 80)

    print("pressure_bias_by_local_time.csv")
    print("pressure_bias_by_solar_longitude.csv")
    print("pressure_bias_across_sols.csv")

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()

