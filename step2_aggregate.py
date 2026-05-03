"""
step2_aggregate.py — Build broker-stock-day and stock-day aggregate tables

Usage:
    python step2_aggregate.py

Reads:  data/floorsheet/*.parquet
Writes: data/broker_stock_day.parquet
        data/stock_day.parquet
"""

import pandas as pd
from pathlib import Path
import logging
import time

DATA_DIR = Path("data/floorsheet")
OUT_DIR = Path("data")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_all():
    files = sorted(DATA_DIR.glob("*.parquet"))
    if not files:
        log.error("No floorsheet files found in data/floorsheet/")
        return None

    log.info(f"Loading {len(files)} floorsheet files...")
    dfs = []
    for f in files:
        df = pd.read_parquet(f)
        df["date"] = f.stem
        dfs.append(df)

    all_data = pd.concat(dfs, ignore_index=True)
    log.info(f"  {len(all_data):,} total rows across {len(files)} days")
    return all_data


def build_broker_stock_day(df):
    log.info("Building broker-stock-day aggregates...")

    # buy side
    buys = (
        df.groupby(["date", "symbol", "buyer"])
        .agg(buy_qty=("quantity", "sum"), buy_amt=("amount", "sum"), buy_trades=("quantity", "count"))
        .reset_index()
        .rename(columns={"buyer": "broker"})
    )

    # sell side
    sells = (
        df.groupby(["date", "symbol", "seller"])
        .agg(sell_qty=("quantity", "sum"), sell_amt=("amount", "sum"), sell_trades=("quantity", "count"))
        .reset_index()
        .rename(columns={"seller": "broker"})
    )

    # self deals (buyer == seller on same trade)
    self_mask = df["buyer"] == df["seller"]
    if self_mask.any():
        self_deals = (
            df[self_mask]
            .groupby(["date", "symbol", "buyer"])
            .agg(self_qty=("quantity", "sum"))
            .reset_index()
            .rename(columns={"buyer": "broker"})
        )
    else:
        self_deals = pd.DataFrame(columns=["date", "symbol", "broker", "self_qty"])

    # merge
    bsd = buys.merge(sells, on=["date", "symbol", "broker"], how="outer")
    bsd = bsd.merge(self_deals, on=["date", "symbol", "broker"], how="left")
    bsd = bsd.fillna(0)
    bsd["net_qty"] = bsd["buy_qty"] - bsd["sell_qty"]

    log.info(f"  {len(bsd):,} broker-stock-day rows")
    return bsd


def build_stock_day(df):
    log.info("Building stock-day aggregates...")

    # sort by transaction ID to get correct open/close
    df_sorted = df.sort_values(["date", "symbol", "transaction"])

    ohlcv = (
        df_sorted.groupby(["date", "symbol"])
        .agg(
            open=("rate", "first"),
            high=("rate", "max"),
            low=("rate", "min"),
            close=("rate", "last"),
            volume=("quantity", "sum"),
            amount=("amount", "sum"),
            trades=("quantity", "count"),
        )
        .reset_index()
    )
    ohlcv["vwap"] = ohlcv["amount"] / ohlcv["volume"]

    # unique buyer/seller counts
    buyers = df.groupby(["date", "symbol"])["buyer"].nunique().reset_index()
    buyers.columns = ["date", "symbol", "unique_buyers"]

    sellers = df.groupby(["date", "symbol"])["seller"].nunique().reset_index()
    sellers.columns = ["date", "symbol", "unique_sellers"]

    # self-deal volume
    self_mask = df["buyer"] == df["seller"]
    if self_mask.any():
        sd_vol = (
            df[self_mask]
            .groupby(["date", "symbol"])["quantity"]
            .sum()
            .reset_index()
        )
        sd_vol.columns = ["date", "symbol", "self_deal_vol"]
    else:
        sd_vol = pd.DataFrame(columns=["date", "symbol", "self_deal_vol"])

    # merge
    result = ohlcv.merge(buyers, on=["date", "symbol"])
    result = result.merge(sellers, on=["date", "symbol"])
    result = result.merge(sd_vol, on=["date", "symbol"], how="left")
    result["self_deal_vol"] = result["self_deal_vol"].fillna(0)

    log.info(f"  {len(result):,} stock-day rows")
    return result


if __name__ == "__main__":
    t0 = time.time()

    df = load_all()
    if df is None:
        exit(1)

    bsd = build_broker_stock_day(df)
    bsd.to_parquet(OUT_DIR / "broker_stock_day.parquet", index=False)
    log.info("Saved broker_stock_day.parquet")

    sd = build_stock_day(df)
    sd.to_parquet(OUT_DIR / "stock_day.parquet", index=False)
    log.info("Saved stock_day.parquet")

    elapsed = time.time() - t0
    log.info(f"Done in {elapsed:.1f}s")