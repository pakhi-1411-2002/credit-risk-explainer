import pandas as pd 

df = pd.read_parquet("data/processed/transactions.parquet")
demo = df[df["user_id"] == "U0001"].head(125)
# demo.to_csv("data/demo/demo_transactions.csv", index=False)

columns_with_positions = [(index, col) for index, col in enumerate(df.columns)]
print(columns_with_positions)