"""
yfinance-based OHLCV loader with per-ticker local cache.

Cache layout
------------
  data/
    {TICKER}/
      {TICKER}_{granularity}_{start}_to_{end}.parquet

Examples
--------
  data/GSPC/GSPC_daily_2024-01-01_to_2026-03-19.parquet
  data/VIX/VIX_daily_2020-01-01_to_2026-03-19.parquet
  data/SKEW/SKEW_daily_2015-01-01_to_2024-01-01.parquet

Remote fetch is skipped whenever a matching local file already exists.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

# Root of the local data store (relative to working directory when app runs)
_DATA_ROOT = Path("data")

# Human-readable labels for yfinance interval strings
_INTERVAL_LABEL: dict[str, str] = {
    "1d":  "daily",
    "1wk": "weekly",
    "1mo": "monthly",
    "1h":  "hourly",
    "30m": "30min",
    "15m": "15min",
    "5m":  "5min",
    "1m":  "1min",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_ticker(ticker: str) -> str:
    """Sanitise ticker for use as a directory / filename component."""
    return ticker.replace("^", "").replace("/", "_").upper()


def _cache_path(ticker: str, start: str, end: str, interval: str) -> Path:
    """
    Return the full path for a cache file.

    Structure:  data/{SAFE_TICKER}/{SAFE_TICKER}_{granularity}_{start}_to_{end}.parquet
    """
    safe = _safe_ticker(ticker)
    label = _INTERVAL_LABEL.get(interval, interval)
    filename = f"{safe}_{label}_{start}_to_{end}.parquet"
    return _DATA_ROOT / safe / filename


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_ticker(
    ticker: str = "^GSPC",
    start: str = "2024-01-01",
    end: str | None = None,
    interval: str = "1d",
    cache: bool = True,
) -> pd.DataFrame:
    """
    Load OHLCV data for `ticker` via yfinance, with transparent local caching.

    Data is fetched from Yahoo Finance only when no matching local file exists.
    On first fetch the result is written to:
        data/{TICKER}/{TICKER}_{granularity}_{start}_to_{end}.parquet

    Parameters
    ----------
    ticker   : Yahoo Finance symbol.  Default '^GSPC' (S&P 500).
    start    : Start date as 'YYYY-MM-DD'.  Default '2024-01-01'.
    end      : End date as 'YYYY-MM-DD'.  Defaults to today.
    interval : yfinance interval string ('1d', '1wk', '1h', …).  Default '1d'.
    cache    : Enable local file cache.  Default True.

    Returns
    -------
    pd.DataFrame
        OHLCV indexed by date (timezone-naive Timestamp, normalised to midnight).
        Columns: open, high, low, close, volume.
    """
    if end is None:
        end = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")

    path = _cache_path(ticker, start, end, interval)

    if cache and path.exists():
        return pd.read_parquet(path)

    raw = yf.Ticker(ticker).history(
        start=start, end=end, interval=interval, auto_adjust=True
    )
    if raw.empty:
        raise ValueError(
            f"yfinance returned no data for {ticker} "
            f"[{start} → {end}, interval={interval}]"
        )

    df = raw.copy()
    df.columns = [c.lower() for c in df.columns]
    df.index = pd.to_datetime(df.index).normalize().tz_localize(None)
    df.index.name = "date"
    df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])

    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)

    return df


def cache_info() -> pd.DataFrame:
    """
    Return a summary of all locally cached files.

    Columns: ticker, granularity, start, end, rows, size_kb, path
    """
    rows: list[dict] = []
    for parquet_file in sorted(_DATA_ROOT.rglob("*.parquet")):
        try:
            df = pd.read_parquet(parquet_file)
            parts = parquet_file.stem.split("_")
            rows.append({
                "ticker":      parquet_file.parent.name,
                "granularity": parts[1] if len(parts) > 1 else "?",
                "start":       parts[2] if len(parts) > 2 else "?",
                "end":         parts[4] if len(parts) > 4 else "?",
                "rows":        len(df),
                "size_kb":     round(parquet_file.stat().st_size / 1024, 1),
                "path":        str(parquet_file),
            })
        except Exception:
            rows.append({"path": str(parquet_file), "ticker": "?", "granularity": "?",
                         "start": "?", "end": "?", "rows": 0, "size_kb": 0})
    return pd.DataFrame(rows)


def load_spx(
    start: str = "2024-01-01",
    end: str | None = None,
    cache: bool = True,
) -> pd.DataFrame:
    """Convenience wrapper — loads SPX (^GSPC) daily OHLCV."""
    return load_ticker("^GSPC", start=start, end=end, cache=cache)
