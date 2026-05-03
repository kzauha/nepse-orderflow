# save as diagnose.py and run: python diagnose.py

import pandas as pd
import numpy as np
from pathlib import Path
import glob

print("=" * 60)
print("RAW FLOORSHEET SAMPLE")
print("=" * 60)

files = sorted(glob.glob("data/floorsheet/*.parquet"))
print(f"Files found: {len(files)}")
print(f"First: {files[0]}")
print(f"Last:  {files[-1]}")

raw = pd.read_parquet(files[-1])
print(f"\nColumns: {list(raw.columns)}")
print(f"Shape:   {raw.shape}")
print(f"\nDtypes:\n{raw.dtypes}")
print(f"\nFirst 5 rows:")
print(raw.head(5).to_string())
print(f"\nBuyer sample values: {raw['buyer'].unique()[:10]}")
print(f"Seller sample values: {raw['seller'].unique()[:10]}")
print(f"Symbol sample values: {raw['symbol'].unique()[:10]}")
print(f"Quantity range: {raw['quantity'].min()} to {raw['quantity'].max()}")
print(f"Rate range:     {raw['rate'].min()} to {raw['rate'].max()}")

print()
print("=" * 60)
print("BROKER_STOCK_DAY")
print("=" * 60)

bsd = pd.read_parquet("data/broker_stock_day.parquet")
print(f"Shape:   {bsd.shape}")
print(f"Columns: {list(bsd.columns)}")
print(f"Dtypes:\n{bsd.dtypes}")
print(f"\nFirst 5 rows:")
print(bsd.head(5).to_string())
print(f"\nDate range: {bsd['date'].min()} to {bsd['date'].max()}")
print(f"Unique symbols: {bsd['symbol'].nunique()}")
print(f"Unique brokers: {bsd['broker'].nunique()}")
print(f"\nnet_qty stats:")
print(bsd['net_qty'].describe())

print()
print("=" * 60)
print("PIPELINE ISSUE CHECK")
print("=" * 60)

# check if transaction column exists in raw
has_txn = 'transaction' in raw.columns
print(f"'transaction' column in raw floorsheet: {has_txn}")
if not has_txn:
    print("  -> step2 build_stock_day will FAIL on sort_values('transaction')")
    print(f"  -> Available columns: {list(raw.columns)}")

# check broker ID format
print(f"\nBroker ID format check:")
sample_buyer = str(raw['buyer'].iloc[0])
print(f"  Sample buyer value: '{sample_buyer}' (type: {type(raw['buyer'].iloc[0]).__name__})")
print(f"  Looks like broker number: {sample_buyer.isdigit()}")

# check for null rates or quantities
print(f"\nNull check:")
print(f"  quantity nulls: {raw['quantity'].isna().sum()}")
print(f"  rate nulls:     {raw['rate'].isna().sum()}")
print(f"  buyer nulls:    {raw['buyer'].isna().sum()}")
print(f"  seller nulls:   {raw['seller'].isna().sum()}")

# check amount vs qty*rate
raw['calc_amount'] = raw['quantity'] * raw['rate']
mismatch = ((raw['amount'] - raw['calc_amount']).abs() > 1.0).sum()
print(f"  amount vs qty*rate mismatches: {mismatch}")

print()
print("=" * 60)
print("SYMBOL UNIVERSE")
print("=" * 60)

all_symbols = bsd['symbol'].unique()
print(f"Total symbols: {len(all_symbols)}")
print(f"Sample: {sorted(all_symbols)[:20]}")

# how many trading days per symbol
days_per_symbol = bsd.groupby('symbol')['date'].nunique().sort_values(ascending=False)
print(f"\nTrading days per symbol (top 20):")
print(days_per_symbol.head(20).to_string())
print(f"\nTrading days per symbol (bottom 10):")
print(days_per_symbol.tail(10).to_string())

print()
print("DONE")