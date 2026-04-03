import pandas as pd

df = pd.read_parquet("data/processed/transactions.parquet")

print(df.head())
print(df.shape)
print(df.columns.tolist())

print(df[[
    "monthly_spend_ratio",
    "credit_utilization",
    "missed_payment_flag",
    "emi_to_income_ratio",
    "rolling_30d_spend"
]].describe())