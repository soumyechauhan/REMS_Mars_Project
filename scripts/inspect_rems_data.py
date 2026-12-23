import pandas as pd

file = "data/processed/REMS_RMD_All_Data.csv"

df = pd.read_csv(file, nrows=100000)

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isna().sum().sort_values(ascending=False))

print("\n========== NUMERIC STATISTICS ==========")
numeric = df.select_dtypes(include="number")
print(numeric.describe().T)

print("\n========== UNIQUE VALUES ==========")
for col in [
    "pressure_configuration",
    "humidity_confidence",
    "boom1_confidence",
    "boom2_confidence",
    "pressure_confidence",
]:
    if col in df.columns:
        print(f"\n{col}:")
        print(df[col].value_counts().head(15))

print("\n========== SAMPLE DATA ==========")
print(df.head(10).to_string())
