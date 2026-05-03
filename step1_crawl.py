"""
step1_crawl.py — Download NEPSE floorsheet data from Chukul API (parallel)

Usage:
    python step1_crawl.py probe                         # see what the API returns
    python step1_crawl.py backfill 2026-01-01 -w 8      # parallel backfill, 8 workers
    python step1_crawl.py single 2025-03-23             # one specific date
    python step1_crawl.py retry -w 8                    # re-attempt failed dates
    python step1_crawl.py status                        # show download progress
"""

import requests
import pandas as pd
import time
import sys
import json
from pathlib import Path
from datetime import datetime, timedelta
import logging
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════

DATA_DIR = Path("data/floorsheet")
BASE_URL = "https://chukul.com/api/data/v2/floorsheet/bydate/"

DELAY_BETWEEN_PAGES = 0.5      # seconds (within one date)
MAX_RETRIES = 3

KEEP_COLUMNS = ["symbol", "buyer", "seller", "quantity", "rate", "amount"]

# ═══════════════════════════════════════════════════════════════

DATA_DIR.mkdir(parents=True, exist_ok=True)
FAILED_FILE = Path("data/failed_dates.txt")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("crawl.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# thread-safe lock for writing to failed_dates file
fail_lock = threading.Lock()

# each thread gets its own requests session
thread_local = threading.local()

def get_session():
    if not hasattr(thread_local, "session"):
        thread_local.session = requests.Session()
        thread_local.session.headers.update({
            "User-Agent": "Mozilla/5.0 (compatible; floorsheet-crawler/1.0)",
            "Accept": "application/json",
        })
    return thread_local.session


# ── FETCH ONE PAGE ──────────────────────────────────────────

def fetch_page(date_str: str, page: int) -> Optional[dict]:
    url = f"{BASE_URL}?date={date_str}&page={page}&size=9999999"
    s = get_session()

    for attempt in range(MAX_RETRIES):
        try:
            resp = s.get(url, timeout=30)

            if resp.status_code == 404:
                return None
            if resp.status_code == 429:
                wait = 15 * (attempt + 1)
                log.warning(f"  [{date_str}] Rate limited. Waiting {wait}s")
                time.sleep(wait)
                continue

            resp.raise_for_status()
            data = resp.json()

            if "data" in data and isinstance(data["data"], list) and len(data["data"]) == 0:
                return None

            return data

        except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
            wait = 2 ** (attempt + 1)
            log.warning(f"  [{date_str}] Attempt {attempt+1}/{MAX_RETRIES} failed: {e}")
            time.sleep(wait)

    return None


# ── CRAWL ONE FULL DAY ──────────────────────────────────────

def crawl_date(date_str: str) -> Optional[pd.DataFrame]:
    all_rows = []
    page = 1

    raw = fetch_page(date_str, page)
    if raw is None:
        return None

    rows = raw.get("data", [])
    last_page = int(raw.get("last_page", 1))

    if not rows:
        return None

    if "buyer" not in rows[0] or "seller" not in rows[0]:
        log.warning(f"  [{date_str}] buyer/seller missing (not finalized)")
        return None

    all_rows.extend(rows)

    while page < last_page:
        page += 1
        time.sleep(DELAY_BETWEEN_PAGES)

        raw = fetch_page(date_str, page)
        if raw is None:
            break

        rows = raw.get("data", [])
        if not rows:
            break

        all_rows.extend(rows)

    if not all_rows:
        return None

    log.info(f"  [{date_str}] {len(all_rows)} rows across {page} pages")
    return pd.DataFrame(all_rows)


# ── SAVE & VALIDATE ─────────────────────────────────────────

def save(df: pd.DataFrame, date_str: str) -> Optional[Path]:
    available = [c for c in KEEP_COLUMNS if c in df.columns]

    if len(available) < len(KEEP_COLUMNS):
        missing = set(KEEP_COLUMNS) - set(available)
        log.error(f"  [{date_str}] Missing columns: {missing}")
        return None

    df_out = df[available].copy()

    for col in ["quantity", "rate", "amount"]:
        df_out[col] = pd.to_numeric(df_out[col], errors="coerce")

    for col in ["symbol", "buyer", "seller"]:
        df_out[col] = df_out[col].astype(str)

    path = DATA_DIR / f"{date_str}.parquet"
    df_out.to_parquet(path, index=False, engine="pyarrow")
    return path


def validate(path: Path, expected_rows: int, date_str: str) -> bool:
    try:
        df = pd.read_parquet(path)
    except Exception as e:
        log.error(f"  [{date_str}] FAIL: cannot read: {e}")
        return False

    if len(df) != expected_rows:
        log.error(f"  [{date_str}] FAIL: row count {len(df)} vs expected {expected_rows}")
        return False

    calc = df["quantity"] * df["rate"]
    bad = ((df["amount"] - calc).abs() > 1.0).sum()
    if bad > 0:
        log.warning(f"  [{date_str}] {bad} rows where amount != qty * rate")

    symbols = df["symbol"].nunique()
    brokers = pd.concat([df["buyer"], df["seller"]]).nunique()
    log.info(f"  [{date_str}] OK: {len(df)} rows, {symbols} stocks, {brokers} brokers")
    return True


def log_failure(date_str: str, reason: str):
    with fail_lock:
        with open(FAILED_FILE, "a") as f:
            f.write(f"{date_str}|{reason}\n")


# ── PROCESS ONE DATE (called by each thread) ───────────────

def process_date(date_str: str) -> str:
    """Returns: 'downloaded', 'no_data', or 'failed'"""
    path = DATA_DIR / f"{date_str}.parquet"
    if path.exists():
        return "skipped"

    try:
        df = crawl_date(date_str)

        if df is None:
            return "no_data"

        fpath = save(df, date_str)
        if fpath is None:
            log_failure(date_str, "missing_columns")
            return "failed"

        if validate(fpath, len(df), date_str):
            return "downloaded"
        else:
            log_failure(date_str, "validation_failed")
            return "failed"

    except Exception as e:
        log.error(f"  [{date_str}] FAIL: {e}")
        log_failure(date_str, str(e))
        return "failed"


# ── COMMANDS ────────────────────────────────────────────────

def cmd_probe(date_str: Optional[str] = None):
    # use main thread session for probe
    thread_local.session = requests.Session()
    thread_local.session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; floorsheet-crawler/1.0)",
        "Accept": "application/json",
    })

    if date_str is None:
        d = datetime.now() - timedelta(days=1)
        for _ in range(15):
            date_str = d.strftime("%Y-%m-%d")
            log.info(f"Trying {date_str}...")
            raw = fetch_page(date_str, 1)
            if raw is not None:
                rows = raw.get("data", [])
                if rows and "buyer" in rows[0]:
                    break
            d -= timedelta(days=1)
        else:
            log.error("No complete trading day found in last 15 days.")
            return
    else:
        raw = fetch_page(date_str, 1)

    if raw is None:
        log.error(f"No data for {date_str}")
        return

    sample_path = Path("data/api_sample.json")
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sample_path, "w") as f:
        json.dump(raw, f, indent=2, default=str)

    rows = raw.get("data", [])
    last_page = raw.get("last_page", 1)

    print()
    print("=" * 60)
    print(f"  DATE:            {date_str}")
    print(f"  ROWS ON PAGE 1:  {len(rows)}")
    print(f"  LAST PAGE:       {last_page}")
    print(f"  EST. TOTAL ROWS: ~{len(rows) * last_page}")
    print()

    if rows:
        print("  FIELDS IN EACH ROW:")
        for k, v in rows[0].items():
            print(f"    {k:25s} = {v}")

        has_broker = "buyer" in rows[0] and "seller" in rows[0]
        print()
        if has_broker:
            print("  BROKER IDs: PRESENT")
        else:
            print("  BROKER IDs: MISSING (date not finalized?)")

    print()
    print(f"  Full response saved to {sample_path}")
    print("=" * 60)
    print()


def cmd_backfill(start_date: str, workers: int = 8):
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.now() - timedelta(days=1)
    total_cal = (end - start).days + 1

    # generate all dates
    all_dates = []
    d = start
    while d <= end:
        date_str = d.strftime("%Y-%m-%d")
        if not (DATA_DIR / f"{date_str}.parquet").exists():
            all_dates.append(date_str)
        d += timedelta(days=1)

    already = total_cal - len(all_dates)

    log.info(f"Backfill: {start_date} to {end.strftime('%Y-%m-%d')}")
    log.info(f"  {total_cal} calendar days, {already} already downloaded, {len(all_dates)} remaining")
    log.info(f"  Workers: {workers}")
    log.info("")

    if not all_dates:
        log.info("Nothing to download.")
        return

    stats = {"downloaded": 0, "skipped": 0, "no_data": 0, "failed": 0}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_date, d): d for d in all_dates}

        for future in as_completed(futures):
            date_str = futures[future]
            try:
                result = future.result()
                stats[result] += 1
            except Exception as e:
                log.error(f"  [{date_str}] Thread error: {e}")
                stats["failed"] += 1

    log.info("")
    log.info("=" * 50)
    log.info(f"  Downloaded:  {stats['downloaded']}")
    log.info(f"  No data:     {stats['no_data']} (weekends/holidays)")
    log.info(f"  Failed:      {stats['failed']}")
    if stats["failed"] > 0:
        log.info(f"  Run 'python step1_crawl.py retry' to re-attempt")
    log.info("=" * 50)


def cmd_single(date_str: str):
    # set up session for main thread
    thread_local.session = requests.Session()
    thread_local.session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; floorsheet-crawler/1.0)",
        "Accept": "application/json",
    })

    result = process_date(date_str)
    log.info(f"{date_str}: {result}")


def cmd_retry(workers: int = 8):
    if not FAILED_FILE.exists():
        log.info("No failures to retry")
        return

    dates = []
    with open(FAILED_FILE) as f:
        for line in f:
            d = line.strip().split("|")[0]
            if d:
                dates.append(d)

    dates = sorted(set(dates))

    if not dates:
        log.info("No failures to retry")
        return

    # delete bad files
    for date_str in dates:
        bad_path = DATA_DIR / f"{date_str}.parquet"
        if bad_path.exists():
            bad_path.unlink()

    FAILED_FILE.unlink()

    log.info(f"Retrying {len(dates)} failed dates with {workers} workers")

    stats = {"downloaded": 0, "skipped": 0, "no_data": 0, "failed": 0}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_date, d): d for d in dates}

        for future in as_completed(futures):
            date_str = futures[future]
            try:
                result = future.result()
                stats[result] += 1
            except Exception as e:
                log.error(f"  [{date_str}] Thread error: {e}")
                stats["failed"] += 1

    log.info(f"Retry done: {stats}")


def cmd_status():
    files = sorted(DATA_DIR.glob("*.parquet"))

    if not files:
        print("No data downloaded yet.")
        return

    dates = [f.stem for f in files]
    total_rows = 0
    total_size = 0

    for f in files:
        total_size += f.stat().st_size
        try:
            df = pd.read_parquet(f, columns=["symbol"])
            total_rows += len(df)
        except:
            pass

    print()
    print("=" * 50)
    print(f"  Trading days downloaded:  {len(files)}")
    print(f"  Date range:  {dates[0]} to {dates[-1]}")
    print(f"  Total rows:  {total_rows:,}")
    print(f"  Total size:  {total_size / 1024 / 1024:.1f} MB")
    print("=" * 50)
    print()


# ── MAIN ────────────────────────────────────────────────────

def parse_workers(args) -> int:
    for i, a in enumerate(args):
        if a == "-w" and i + 1 < len(args):
            return int(args[i + 1])
    return 8  # default


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    cmd = sys.argv[1].lower()
    workers = parse_workers(sys.argv)

    if cmd == "probe":
        cmd_probe(sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else None)
    elif cmd == "backfill":
        if len(sys.argv) < 3:
            print("Usage: python step1_crawl.py backfill 2026-01-01 -w 8")
            sys.exit(1)
        cmd_backfill(sys.argv[2], workers)
    elif cmd == "single":
        if len(sys.argv) < 3:
            print("Usage: python step1_crawl.py single 2025-03-23")
            sys.exit(1)
        cmd_single(sys.argv[2])
    elif cmd == "retry":
        cmd_retry(workers)
    elif cmd == "status":
        cmd_status()
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)