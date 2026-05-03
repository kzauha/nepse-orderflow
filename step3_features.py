"""
step3_features.py — Compute the 7 core accumulation features

Usage:
    python step3_features.py

Reads:  data/broker_stock_day.parquet
        data/stock_day.parquet
Writes: data/features.parquet
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import time

OUT_DIR = Path("data")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def compute_hhi(bsd):
    """Buy HHI and Sell HHI per (date, symbol)."""
    log.info("Computing daily HHI...")

    results = []

    for (date, symbol), group in bsd.groupby(["date", "symbol"]):
        row = {"date": date, "symbol": symbol}

        # buy HHI
        total_buy = group["buy_qty"].sum()
        if total_buy > 0:
            shares = group.loc[group["buy_qty"] > 0, "buy_qty"] / total_buy
            row["buy_hhi"] = (shares ** 2).sum()
        else:
            row["buy_hhi"] = 0.0

        # sell HHI
        total_sell = group["sell_qty"].sum()
        if total_sell > 0:
            shares = group.loc[group["sell_qty"] > 0, "sell_qty"] / total_sell
            row["sell_hhi"] = (shares ** 2).sum()
        else:
            row["sell_hhi"] = 0.0

        results.append(row)

    hhi = pd.DataFrame(results)
    log.info(f"  {len(hhi):,} stock-day HHI values")
    return hhi


def compute_top_buyers_and_overlap(bsd, top_n=5):
    """Top N buyers per stock-day, and Jaccard overlap with previous day."""
    log.info("Computing top buyer overlap...")

    # for each (date, symbol), get top N buyers by buy_qty
    buy_data = bsd[bsd["buy_qty"] > 0][["date", "symbol", "broker", "buy_qty"]].copy()
    buy_data = buy_data.sort_values("buy_qty", ascending=False)
    top = buy_data.groupby(["date", "symbol"]).head(top_n)
    top_sets = top.groupby(["date", "symbol"])["broker"].apply(frozenset).reset_index()
    top_sets.columns = ["date", "symbol", "top_buyers"]

    # sort by symbol then date for consecutive-day comparison
    top_sets = top_sets.sort_values(["symbol", "date"]).reset_index(drop=True)

    overlaps = []
    prev_symbol = None
    prev_set = None

    for _, row in top_sets.iterrows():
        if row["symbol"] == prev_symbol and prev_set is not None:
            inter = len(row["top_buyers"] & prev_set)
            union = len(row["top_buyers"] | prev_set)
            jaccard = inter / union if union > 0 else 0.0
        else:
            jaccard = np.nan

        overlaps.append({
            "date": row["date"],
            "symbol": row["symbol"],
            "buyer_overlap": jaccard,
            "top_buyers": row["top_buyers"],
        })

        prev_symbol = row["symbol"]
        prev_set = row["top_buyers"]

    result = pd.DataFrame(overlaps)
    log.info(f"  {len(result):,} overlap values")
    return result


def compute_all_features(sd, hhi, overlap_df):
    """Merge and compute rolling features."""
    log.info("Computing rolling features...")

    feat = sd.merge(hhi, on=["date", "symbol"], how="left")
    feat = feat.merge(
        overlap_df[["date", "symbol", "buyer_overlap"]],
        on=["date", "symbol"],
        how="left",
    )

    # daily self-deal pct and vwap divergence
    feat["self_deal_pct"] = (feat["self_deal_vol"] / feat["volume"]).fillna(0)
    feat["vwap_div"] = (feat["vwap"] - feat["close"]) / feat["close"]

    feat = feat.sort_values(["symbol", "date"]).reset_index(drop=True)

    # rolling features per stock
    parts = []
    n_stocks = feat["symbol"].nunique()
    done = 0

    for symbol, g in feat.groupby("symbol"):
        g = g.copy()

        # rolling 5-day means
        g["buy_hhi_5d"] = g["buy_hhi"].rolling(5, min_periods=3).mean()
        g["sell_hhi_5d"] = g["sell_hhi"].rolling(5, min_periods=3).mean()
        g["self_deal_pct_5d"] = g["self_deal_pct"].rolling(5, min_periods=3).mean()
        g["vwap_div_5d"] = g["vwap_div"].rolling(5, min_periods=3).mean()
        g["buyer_overlap_5d"] = g["buyer_overlap"].rolling(5, min_periods=2).mean()

        # concentration asymmetry
        sell_hhi_safe = g["sell_hhi_5d"].replace(0, np.nan)
        g["conc_asymmetry_5d"] = (g["buy_hhi_5d"] / sell_hhi_safe).clip(upper=20)

        # price position in 20-day range
        hi20 = g["close"].rolling(20, min_periods=5).max()
        lo20 = g["close"].rolling(20, min_periods=5).min()
        rng = (hi20 - lo20).replace(0, np.nan)
        g["price_position"] = ((g["close"] - lo20) / rng).fillna(0.5)

        # volume ratio vs 20-day average
        avg20 = g["volume"].rolling(20, min_periods=5).mean()
        g["volume_ratio_20d"] = g["volume"] / avg20

        # accumulation streak (consecutive days with asymmetry > 1.5)
        streak = []
        current = 0
        for val in g["conc_asymmetry_5d"]:
            if pd.notna(val) and val > 1.5:
                current += 1
            else:
                current = 0
            streak.append(current)
        g["accum_streak"] = streak

        parts.append(g)
        done += 1
        if done % 100 == 0:
            log.info(f"  {done}/{n_stocks} stocks processed")

    result = pd.concat(parts, ignore_index=True)

    keep = [
        "date", "symbol",
        "open", "high", "low", "close", "volume", "vwap", "trades",
        "unique_buyers", "unique_sellers", "self_deal_vol",
        "buy_hhi", "sell_hhi",
        "buy_hhi_5d", "sell_hhi_5d", "conc_asymmetry_5d",
        "buyer_overlap_5d", "self_deal_pct_5d", "vwap_div_5d",
        "price_position", "volume_ratio_20d", "accum_streak",
    ]
    result = result[[c for c in keep if c in result.columns]]

    log.info(f"  {len(result):,} total feature rows")
    return result


if __name__ == "__main__":
    t0 = time.time()

    bsd = pd.read_parquet(OUT_DIR / "broker_stock_day.parquet")
    sd = pd.read_parquet(OUT_DIR / "stock_day.parquet")
    log.info(f"Loaded {len(bsd):,} broker-stock-day, {len(sd):,} stock-day rows")

    hhi = compute_hhi(bsd)
    overlap = compute_top_buyers_and_overlap(bsd)
    features = compute_all_features(sd, hhi, overlap)

    features.to_parquet(OUT_DIR / "features.parquet", index=False)
    log.info(f"Saved features.parquet ({len(features):,} rows)")
    log.info(f"Done in {time.time() - t0:.1f}s")