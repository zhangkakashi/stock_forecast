"""
Download and cache OHLCV data from Yahoo Finance via yfinance.

Caching strategy
────────────────
Each ticker gets ONE cache file:  data/{TICKER}.csv
When load_data() is called it checks whether the cache already covers the
requested [start, end] range.
  • If the cache fully covers the range → load from disk, no network call.
  • If the cache is missing some recent (or early) dates → download only the
    gap, merge with the cache, and save the updated file.
  • If no cache exists → download the full range and create the file.
"""
import os
import glob
import yfinance as yf
import pandas as pd
from datetime import timedelta

from src.config import DATA_DIR


def _cache_path(ticker: str) -> str:
    """Return the canonical cache file path for a ticker."""
    return os.path.join(DATA_DIR, f"{ticker}.csv")


def _load_cache(ticker: str):
    """Load existing cache; return DataFrame or None."""
    path = _cache_path(ticker)

    # Also try to pick up legacy files named like AAPL_2015-01-01_2024-12-31.csv
    if not os.path.exists(path):
        pattern = os.path.join(DATA_DIR, f"{ticker}_*.csv")
        legacy = sorted(glob.glob(pattern))
        if legacy:
            # Use the newest legacy file as seed
            path = legacy[-1]

    if os.path.exists(path):
        df = pd.read_csv(path, index_col="Date", parse_dates=True)
        return df
    return None


def _download(ticker: str, start: str, end: str,
              allow_empty: bool = False) -> pd.DataFrame | None:
    """Download OHLCV from Yahoo Finance.

    If *allow_empty* is True the function returns None instead of raising
    when Yahoo returns no rows (e.g. the gap spans only holidays/weekends).
    """
    print(f"[DataFetcher] Downloading {ticker}  {start} -> {end} ...")
    df = yf.download(ticker, start=start, end=end, auto_adjust=True)
    if df.empty:
        if allow_empty:
            print(f"[DataFetcher] No new data for {ticker} in {start} -> {end} (non-trading days?)")
            return None
        raise ValueError(f"No data returned for ticker '{ticker}'. "
                         "Check the symbol and date range.")
    # Flatten MultiIndex columns if present (yfinance ≥ 0.2)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index.name = "Date"
    return df


def load_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Return a DataFrame with OHLCV columns indexed by Date.
    Uses incremental caching – only downloads the dates not yet on disk.
    """
    req_start = pd.Timestamp(start)
    req_end   = pd.Timestamp(end)

    cached = _load_cache(ticker)

    if cached is not None and not cached.empty:
        cache_start = cached.index.min()
        cache_end   = cached.index.max()

        need_before = req_start < cache_start
        # yfinance `end` is exclusive, so to get data for req_end we must
        # pass end = req_end + 1 day.  The cache is "complete" only when
        # cache_end >= req_end.  Use >= to avoid off-by-one: if today is a
        # trading day and cache_end == yesterday, we still need to fetch.
        need_after  = req_end > cache_end

        if not need_before and not need_after:
            # Cache fully covers the request
            print(f"[DataFetcher] Cache hit  ({cache_start.date()} -> {cache_end.date()})")
            df = cached.loc[req_start:req_end]
            return df

        parts = [cached]

        if need_before:
            early = _download(ticker, start, str(cache_start.date()),
                              allow_empty=True)
            if early is not None:
                parts.insert(0, early)

        if need_after:
            # Start one day after the last cached date
            fetch_start = (cache_end + timedelta(days=1)).strftime("%Y-%m-%d")
            # yfinance end is exclusive – add 1 day so the end date itself
            # is included in the request
            fetch_end = (req_end + timedelta(days=1)).strftime("%Y-%m-%d")
            late = _download(ticker, fetch_start, fetch_end, allow_empty=True)
            if late is not None:
                parts.append(late)

        combined = pd.concat(parts)
        combined = combined[~combined.index.duplicated(keep="last")]
        combined.sort_index(inplace=True)

        # Save updated cache
        save_path = _cache_path(ticker)
        combined.to_csv(save_path)
        print(f"[DataFetcher] Cache updated -> {save_path}  "
              f"({combined.index.min().date()} -> {combined.index.max().date()})")

        return combined.loc[req_start:req_end]

    # No cache at all – full download
    # yfinance end is exclusive, add 1 day so end date is included
    dl_end = (req_end + timedelta(days=1)).strftime("%Y-%m-%d")
    df = _download(ticker, start, dl_end)
    save_path = _cache_path(ticker)
    df.to_csv(save_path)
    print(f"[DataFetcher] Cached to {save_path}")
    return df

