import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


def create_trajectory(output_file, latitude, longitude, max_height, step):
    """
    Create Mars-GRAM trajectory input.

    Mars-GRAM trajectory columns:
    elapsed_time_seconds, height_km, latitude_deg, longitude_deg
    """

    heights_m = np.arange(0, max_height, step)
    heights_m = np.append(heights_m, max_height)

    trajectory = pd.DataFrame({
        "elapsed_time_s": np.arange(len(heights_m), dtype=float),
        "height_km": heights_m / 1000.0,
        "latitude_deg": latitude,
        "longitude_deg": longitude
    })

    # Mars-GRAM expects four values per line, without a header.
    trajectory.to_csv(
        output_file,
        sep=" ",
        header=False,
        index=False,
        float_format="%.8f"
    )

    print(f"Trajectory created: {output_file}")
    print(f"Altitude points: {len(trajectory)}")

    return trajectory


def run_mars_gram(executable, input_file):
    """Run Mars-GRAM using its configured NAMELIST input file."""

    executable = Path(executable).expanduser().resolve()
    input_file = Path(input_file).expanduser().resolve()

    if not executable.exists():
        raise FileNotFoundError(f"Mars-GRAM executable not found: {executable}")

    if not input_file.exists():
        raise FileNotFoundError(f"Mars-GRAM input file not found: {input_file}")

    print("\nRunning Mars-GRAM...")

    subprocess.run(
        [str(executable), str(input_file)],
        cwd=str(input_file.parent),
        check=True
    )

    print("Mars-GRAM execution completed.")


def process_output(input_csv, output_csv, max_height):
    """Convert Mars-GRAM output altitude from km to metres."""

    input_csv = Path(input_csv)

    if not input_csv.exists():
        raise FileNotFoundError(
            f"Mars-GRAM output CSV not found: {input_csv}\n"
            "Check ColumnFileName in your NAMELIST configuration."
        )

    df = pd.read_csv(input_csv)

    if "Height_km" not in df.columns:
        raise ValueError(
            "Height_km column not found. "
            f"Available columns: {list(df.columns)}"
        )

    df["Altitude_m"] = df["Height_km"] * 1000.0

    # Keep only the requested near-surface altitude range.
    df = df[
        (df["Altitude_m"] >= -0.001) &
        (df["Altitude_m"] <= max_height + 0.001)
    ].copy()

    df.sort_values("Altitude_m", inplace=True)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_csv, index=False)

    print("\nDATASET GENERATED")
    print("=" * 55)
    print(f"Output: {output_csv}")
    print(f"Records: {len(df)}")
    print(f"Altitude range: {df['Altitude_m'].min():.3f} to "
          f"{df['Altitude_m'].max():.3f} metres")

    print("\nAvailable atmospheric variables:")
    print(df.columns.tolist())

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Generate a Mars atmospheric altitude dataset using Mars-GRAM."
    )

    parser.add_argument("--executable", required=True,
                        help="Path to Mars-GRAM Linux executable")

    parser.add_argument("--input", required=True,
                        help="Path to configured Mars-GRAM NAMELIST input file")

    parser.add_argument("--latitude", type=float, required=True,
                        help="Mars latitude in degrees")

    parser.add_argument("--longitude", type=float, required=True,
                        help="Mars longitude in degrees")

    parser.add_argument("--max-height", type=float, default=7.62,
                        help="Maximum altitude in metres")

    parser.add_argument("--step", type=float, default=1.0,
                        help="Altitude interval in metres")

    parser.add_argument("--trajectory",
                        default="data/raw/mars_gram/drone_trajectory.txt")

    parser.add_argument("--raw-output",
                        default="data/raw/mars_gram/OUTPUT.csv")

    parser.add_argument("--output",
                        default="data/processed/drone/mars_altitude_dataset.csv")

    args = parser.parse_args()

    project_dir = Path.cwd()

    trajectory_file = project_dir / args.trajectory
    raw_output = project_dir / args.raw_output
    final_output = project_dir / args.output

    trajectory_file.parent.mkdir(parents=True, exist_ok=True)
    raw_output.parent.mkdir(parents=True, exist_ok=True)

    if args.max_height <= 0 or args.step <= 0:
        parser.error("--max-height and --step must be positive")

    if args.step > args.max_height:
        parser.error("--step cannot exceed --max-height")

    # Step 1: Generate altitude trajectory.
    create_trajectory(
        trajectory_file,
        args.latitude,
        args.longitude,
        args.max_height,
        args.step
    )

    # Step 2: Run Mars-GRAM.
    run_mars_gram(
        args.executable,
        args.input
    )

    # Step 3: Process generated atmospheric data.
    process_output(
        raw_output,
        final_output,
        args.max_height
    )


if __name__ == "__main__":
    main()

