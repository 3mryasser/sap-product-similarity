import pandas as pd
from pathlib import Path

data_path = Path("data") / "marketing_sample_for_amazon_com-amazon_fashion_products__20200201_20200430__30k_data.ldjson"

df = pd.read_json(data_path, lines=True)

print("Shape:", df.shape)
print()
print("Columns:")
print(df.columns.tolist())
print()
print("First 5 product IDs:")
print(df["uniq_id"].head())
print()
print("First row:")
print(df.iloc[0])