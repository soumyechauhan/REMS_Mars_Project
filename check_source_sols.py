import pandas as pd

FILE = "data/processed/REMS_RMD_All_Data.csv"

print("Checking original converted CSV...")

min_sol = float("inf")
max_sol = float("-inf")
total_rows = 0
sol_counts = {}

for i, chunk in enumerate(
    pd.read_csv(
        FILE,
        usecols=["sol"],
        chunksize=500000
    ),
    start=1
):
    chunk["sol"] = pd.to_numeric(
        chunk["sol"],
        errors="coerce"
    )

    chunk = chunk.dropna(subset=["sol"])

    total_rows += len(chunk)

    min_sol = min(min_sol, chunk["sol"].min())
    max_sol = max(max_sol, chunk["sol"].max())

    counts = chunk["sol"].value_counts()

    for sol, count in counts.items():
        sol_counts[sol] = sol_counts.get(sol, 0) + count

    print(f"Processed chunk {i}")

print("\n" + "="*60)
print("ORIGINAL DATASET DIAGNOSTICS")
print("="*60)

print("Total rows:", total_rows)
print("Minimum Sol:", min_sol)
print("Maximum Sol:", max_sol)

print("Unique Sols:", len(sol_counts))

print("\nLast 20 available Sols:")

for sol in sorted(sol_counts.keys())[-20:]:
    print(int(sol), sol_counts[sol])

print("\nExpected Sols missing from original CSV:")

missing = [
    sol for sol in range(3903, 4968)
    if sol not in sol_counts
]

print(missing)

print("\nTotal missing Sols:", len(missing))
