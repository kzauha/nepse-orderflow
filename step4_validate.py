"""
step4_validate.py — Visual validation and signal scanning

Usage:
    python step4_validate.py --scan                # find current accumulation signals
    python step4_validate.py SYMBOL                # plot one stock
    python step4_validate.py SYMBOL1 SYMBOL2 ...   # plot multiple stocks

Reads: data/features.parquet
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import sys
from pathlib import Path
from datetime import datetime

DATA_DIR = Path("data")


def load_features():
    path = DATA_DIR / "features.parquet"
    if not path.exists():
        print("features.parquet not found. Run step2 and step3 first.")
        sys.exit(1)
    df = pd.read_parquet(path)
    df["date_dt"] = pd.to_datetime(df["date"])
    return df


def plot_stock(symbol, features):
    df = features[features["symbol"] == symbol].sort_values("date_dt").copy()

    if len(df) == 0:
        print(f"No data for {symbol}")
        return
    if len(df) < 5:
        print(f"Only {len(df)} days for {symbol}, need at least 5")
        return

    dates = df["date_dt"].values

    fig, axes = plt.subplots(4, 1, figsize=(16, 11), sharex=True)
    fig.suptitle(f"{symbol} -- Accumulation Analysis ({df['date'].iloc[0]} to {df['date'].iloc[-1]})", fontsize=13, fontweight="bold")

    # ── panel 1: price ──
    ax = axes[0]
    ax.plot(dates, df["close"], "k-", linewidth=1.2)
    ax.fill_between(dates, df["low"], df["high"], alpha=0.1, color="gray")
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.3)

    # ── panel 2: concentration asymmetry + buy HHI ──
    ax = axes[1]
    color_asym = "#d62728"
    color_hhi = "#1f77b4"

    ax.plot(dates, df["conc_asymmetry_5d"], color=color_asym, linewidth=1.2, label="Conc. Asymmetry (5d)")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)
    ax.axhline(y=2.0, color=color_asym, linestyle=":", alpha=0.3, linewidth=0.8)
    ax.set_ylabel("Asymmetry", color=color_asym)
    ax.tick_params(axis="y", labelcolor=color_asym)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(dates, df["buy_hhi_5d"], color=color_hhi, linewidth=1, alpha=0.7, label="Buy HHI (5d)")
    ax2.set_ylabel("Buy HHI", color=color_hhi)
    ax2.tick_params(axis="y", labelcolor=color_hhi)
    ax2.legend(loc="upper right", fontsize=8)

    # ── panel 3: buyer overlap + self deal ──
    ax = axes[2]
    color_overlap = "#2ca02c"
    color_self = "#9467bd"

    ax.plot(dates, df["buyer_overlap_5d"], color=color_overlap, linewidth=1.2, label="Buyer Overlap (5d)")
    ax.set_ylabel("Overlap", color=color_overlap)
    ax.tick_params(axis="y", labelcolor=color_overlap)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(dates, df["self_deal_pct_5d"], color=color_self, linewidth=1, alpha=0.7, label="Self-Deal % (5d)")
    ax2.set_ylabel("Self-Deal %", color=color_self)
    ax2.tick_params(axis="y", labelcolor=color_self)
    ax2.legend(loc="upper right", fontsize=8)

    # ── panel 4: volume ratio + VWAP divergence ──
    ax = axes[3]
    color_vol = "#4682b4"
    color_vwap = "#ff7f0e"

    ax.bar(dates, df["volume_ratio_20d"].fillna(0), width=0.8, alpha=0.5, color=color_vol, label="Vol Ratio (20d)")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.4)
    ax.set_ylabel("Vol Ratio", color=color_vol)
    ax.tick_params(axis="y", labelcolor=color_vol)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(dates, df["vwap_div_5d"], color=color_vwap, linewidth=1.2, label="VWAP Div (5d)")
    ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.4)
    ax2.set_ylabel("VWAP Div", color=color_vwap)
    ax2.tick_params(axis="y", labelcolor=color_vwap)
    ax2.legend(loc="upper right", fontsize=8)

    # format x-axis
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    # save to file and show
    out_path = DATA_DIR / f"chart_{symbol}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Chart saved: {out_path}")
    plt.show()


def scan(features):
    """Find stocks showing accumulation signals right now."""
    dates_sorted = sorted(features["date"].unique())

    if len(dates_sorted) < 3:
        print("Need at least 3 trading days. Download more data.")
        return

    # use last 3 trading days
    recent_dates = dates_sorted[-3:]
    recent = features[features["date"].isin(recent_dates)]

    scores = (
        recent.groupby("symbol")
        .agg(
            close=("close", "last"),
            conc_asymmetry=("conc_asymmetry_5d", "mean"),
            buy_hhi=("buy_hhi_5d", "mean"),
            buyer_overlap=("buyer_overlap_5d", "mean"),
            self_deal=("self_deal_pct_5d", "mean"),
            vwap_div=("vwap_div_5d", "mean"),
            vol_ratio=("volume_ratio_20d", "mean"),
            price_pos=("price_position", "last"),
            streak=("accum_streak", "max"),
            avg_volume=("volume", "mean"),
        )
        .reset_index()
    )

    # drop stocks with insufficient data
    scores = scores.dropna(subset=["conc_asymmetry", "buy_hhi"])

    # filter for accumulation pattern
    signals = scores[
        (scores["conc_asymmetry"] > 1.5)
        & (scores["buy_hhi"] > 0.08)
        & (scores["vol_ratio"] > 0.8)
    ].copy()

    signals = signals.sort_values("conc_asymmetry", ascending=False)

    latest = dates_sorted[-1]
    print()
    print("=" * 110)
    print(f"  ACCUMULATION SCAN -- data through {latest}")
    print(f"  Showing stocks with conc_asymmetry > 1.5 and buy_hhi > 0.08")
    print("=" * 110)
    print()

    if len(signals) == 0:
        print("  No stocks passing filters.")
        print()
        return signals

    header = (
        f"  {'Symbol':<10} {'Price':>8} {'Asymm':>8} {'BuyHHI':>8} "
        f"{'Overlap':>8} {'SelfDeal':>8} {'VWAPdiv':>8} {'VolRat':>8} "
        f"{'PricePos':>8} {'Streak':>6} {'AvgVol':>10}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    for _, r in signals.head(30).iterrows():
        line = (
            f"  {r['symbol']:<10} {r['close']:>8.1f} {r['conc_asymmetry']:>8.2f} "
            f"{r['buy_hhi']:>8.3f} {r['buyer_overlap']:>8.2f} "
            f"{r['self_deal']:>8.3f} {r['vwap_div']:>8.4f} "
            f"{r['vol_ratio']:>8.2f} {r['price_pos']:>8.2f} "
            f"{r['streak']:>6.0f} {r['avg_volume']:>10.0f}"
        )
        print(line)

    print()
    print(f"  {len(signals)} stocks total passing filters")
    print(f"  To plot: python step4_validate.py SYMBOL")
    print()

    return signals


if __name__ == "__main__":
    features = load_features()

    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    if sys.argv[1] == "--scan":
        scan(features)
    else:
        for symbol in sys.argv[1:]:
            plot_stock(symbol.upper(), features)