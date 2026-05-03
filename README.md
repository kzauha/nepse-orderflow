# Nepse Orderflow

Current-state documentation for this workspace.

## Snapshot (as of 2026-04-10)

- OS: Windows
- Workspace root: `D:\Projects\Nepse Orderflow`
- Python virtual environment exists at `venv/`
- Root scripts:
  - `step1_crawl.py`
  - `step2_aggregate.py`
  - `step3_features.py`
  - `step4_validate.py`
- Current root files:
  - `crawl.log`
  - `step1_crawl.py`
  - `step2_aggregate.py`
  - `step3_features.py`
  - `step4_validate.py`

## Current Data State

- `data/floorsheet/`: 47 parquet files
- Floorsheet date coverage: `2026-01-01` to `2026-03-23`
- Current files in `data/`:
  - `api_sample.json`
  - `broker_stock_day.parquet`
  - `floorsheet/` (directory)

Not currently present in `data/`:
- `stock_day.parquet`
- `features.parquet`

## What Each Script Does

### 1) `step1_crawl.py` (download and validate raw floorsheet)

Purpose:
- Downloads NEPSE floorsheet data by date from Chukul API.
- Writes one parquet per date into `data/floorsheet/`.
- Validates row count and amount consistency.
- Logs failures to `data/failed_dates.txt` and logs activity to `crawl.log`.

Main commands:
- `python step1_crawl.py probe`
- `python step1_crawl.py backfill 2026-01-01 -w 8`
- `python step1_crawl.py single 2025-03-23`
- `python step1_crawl.py retry -w 8`
- `python step1_crawl.py status`

Expected output:
- Daily parquet files in `data/floorsheet/`
- API sample at `data/api_sample.json`

### 2) `step2_aggregate.py` (build aggregate tables)

Purpose:
- Reads all floorsheet parquet files.
- Builds broker-stock-day table and stock-day OHLCV-style table.

Reads:
- `data/floorsheet/*.parquet`

Writes:
- `data/broker_stock_day.parquet`
- `data/stock_day.parquet`

### 3) `step3_features.py` (compute accumulation features)

Purpose:
- Reads aggregate tables.
- Computes concentration and behavior features (HHI, overlap, asymmetry, rolling stats, streak).

Reads:
- `data/broker_stock_day.parquet`
- `data/stock_day.parquet`

Writes:
- `data/features.parquet`

### 4) `step4_validate.py` (scan signals and plot charts)

Purpose:
- Reads feature table.
- Runs accumulation scan using recent 3-day summary.
- Generates multi-panel chart PNG for selected symbols.

Reads:
- `data/features.parquet`

Commands:
- `python step4_validate.py --scan`
- `python step4_validate.py SYMBOL`
- `python step4_validate.py SYMBOL1 SYMBOL2 ...`

Writes:
- `data/chart_SYMBOL.png`

## Current Pipeline Status

- Raw download stage: available and populated (`data/floorsheet/` has 47 days).
- Aggregate stage: partially available (`broker_stock_day.parquet` exists).
- Feature stage: not yet materialized in current data folder (`features.parquet` missing).
- Validation/scan stage: script exists, but requires `features.parquet` first.

## To Rebuild End-to-End From Current State

From workspace root:

```bash
python step2_aggregate.py
python step3_features.py
python step4_validate.py --scan
```

Then plot any symbol:

```bash
python step4_validate.py NABIL
```

## Notes

- `step2_aggregate.py` expects a `transaction` column for open/close ordering in stock-day aggregation.
- `step1_crawl.py` currently keeps only these columns in saved parquet:
  - `symbol`, `buyer`, `seller`, `quantity`, `rate`, `amount`
- If `transaction` is not present in the floorsheet parquet files, running step 2 may fail until code is adjusted.
