import pandas as pd
import numpy as np

FILE = "data/forecasting/REMS_Minute_Refined.csv"
HORIZON = 60

df = pd.read_csv(FILE).sort_values("minute_id").reset_index(drop=True)

# Chronological Sol split: 70% / 15% / 15%.
sols = np.sort(df["sol"].unique())

n = len(sols)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_sols = set(sols[:train_end])
val_sols = set(sols[train_end:val_end])
test_sols = set(sols[val_end:])

print("CHRONOLOGICAL SOL SPLIT")
print(f"Training:   {len(train_sols)} Sols ({min(train_sols)}–{max(train_sols)})")
print(f"Validation: {len(val_sols)} Sols ({min(val_sols)}–{max(val_sols)})")
print(f"Testing:    {len(test_sols)} Sols ({min(test_sols)}–{max(test_sols)})")

# Match each forecast origin to its exact future timestamp.
future = df[["minute_id", "sol",
             "ambient_temperature", "pressure",
             "relative_humidity"]].copy()

future["minute_id"] -= HORIZON

pairs = df.merge(
    future,
    on="minute_id",
    how="inner",
    suffixes=("_origin", "_target")
)

# Only retain pairs within the same Sol.
pairs = pairs[pairs["sol_origin"] == pairs["sol_target"]].copy()

print("\nVALID EXACT 60-MINUTE PAIRS")
print("Total same-Sol pairs:", len(pairs))

targets = [
    "ambient_temperature",
    "pressure",
    "relative_humidity"
]

for target in targets:
    valid = pairs[pairs[f"{target}_target"].notna()]

    print(f"\n{target}")
    print("Valid target pairs:", len(valid))

    for name, sol_set in [
        ("Training", train_sols),
        ("Validation", val_sols),
        ("Testing", test_sols)
    ]:
        count = valid["sol_origin"].isin(sol_set).sum()
        print(f"{name}: {count}")

# Check whether the 60-minute interval is continuous.
minute_lookup = set(df["minute_id"])

continuous = pairs[
    pairs["minute_id"].apply(
        lambda x: all(m in minute_lookup for m in range(x, x + HORIZON + 1))
    )
]

print("\nCONTINUITY CHECK")
print("Pairs with every intervening minute present:", len(continuous))
print("Pairs rejected due to intervening gaps:", len(pairs) - len(continuous))
