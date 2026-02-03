import pandas as pd

parquet_path = "data/spam.parquet"   # change if needed
csv_path = "data/spam.csv"

df = pd.read_parquet(parquet_path)
print(df.head())
print(df.columns)

df.to_csv(csv_path, index=False)
print("Saved:", csv_path)
