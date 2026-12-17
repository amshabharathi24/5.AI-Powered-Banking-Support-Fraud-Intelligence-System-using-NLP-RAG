import pandas as pd
from datetime import datetime

tickets = pd.read_csv('data/raw/01_support_tickets.csv')
transactions = pd.read_csv("data/raw/02_transactions.csv")

print("-------01.Supporting_Tickets.csv------")
print("shape:" , tickets.shape)
print("Columns:", tickets.columns.tolist())
print(tickets.head(3))

##Check the category counts
for col in tickets.columns:
    if tickets[col].nunique()<20:
        print(f"\nValue counts for column '{col}':")
        print(tickets[col].value_counts())

print("-------02.Transactions.csv------")
print("shape:" , transactions.shape)
print("Columns:", transactions.columns.tolist())
print(transactions.head(3))

print("\n=== DATA QUALITY CHECK ===")
for name, df in [("01_support_tickets.csv", tickets), ("02_transactions.csv", transactions)]:
    print(f"\n--- {name} ---")
    print("Duplicate rows:", df.duplicated().sum())
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("Missing values: None!")
    else:
        print("Missing values:\n", missing)