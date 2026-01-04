import pandas as pd

df = pd.read_csv("data/Project_2026.csv")

print("\n=== Columns in CSV ===")
print(list(df.columns))

print("\n=== First 5 rows ===")
print(df.head())