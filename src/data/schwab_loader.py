"""
Schwabdev-based OHLCV loader with per-ticker local cache.

Replaces yfinance_loader as the primary data provider.
Falls back to yfinance for symbols not supported by Schwab (e.g. ^SKEW).

Cache layout (shared with yfinance_loader)
------------------------------------------
  data/
    {TICKER}/
      {TICKER}_{granularity}_{start}_to_{end}.parquet

Symbol mapping (Yahoo Finance → Schwab)
---------------------------------------
  ^GSPC  →  $SPX.X
  ^VIX   →  $VIX.X
  ^NDX   →  $NDX.X
  ^RUT   →  $RUT.X
  ^DJI   →  $DJI.X
  ^SKEW  →  (no Schwab equivalent confirmed; falls back to yfinance)
  Other  →  passed through unchanged

Credentials
-----------
  SCHWAB_API_KEY and SCHWAB_APP_SECRET must be set in a .env file at the
  project root (or as real environment variables).

  Copy .env.example → .env and fill in your Schwab Developer Portal credentials.

First-run OAuth
---------------
  On the first data fetch, schwabdev opens a browser for Schwab OAuth login.
  After login, a tokens.json file is created at the project root.
  Subsequent runs load and auto-refresh tokens silently.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load credentials from .env
# ---------------------------------------------------------------------------
load_dotenv()

_API_KEY    = os.environ.get("SCHWAB_API_KEY", "")
_APP_SECRET = os.environ.get("SCHWAB_APP_SECRET", "")
_TOKEN_FILE = "tokens.json"

# ---------------------------------------------------------------------------
# Lazy singleton client — only initialised when first needed
# ---------------------------------------------------------------------------
_client = None

def _get_client():
    global _client
    if _client is None:
        if not _API_KEY or not _APP_SECRET:
            raise EnvironmentError(
                "SCHWAB_API_KEY and SCHWAB_APP_SECRET must be set in your .env file. "
                "Copy .env.example → .env and fill in your Schwab Developer Portal credentials."
            )
        from schwabdev import Client
        _client = Client(_API_KEY, _APP_SECRET, tokens_file=_TOKEN_FILE)
    return _client


# ---------------------------------------------------------------------------
# Symbol and frequency mapping tables
# ---------------------------------------------------------------------------

# Yahoo Finance symbol → Schwab symbol.
# Symbols NOT in this map that start with "^" will fall back to yfinance.
_SYMBOL_MAP: dict[str, str] = {
    "^GSPC": "$SPX.X",
    "^SPX":  "$SPX.X",
    "^VIX":  "$VIX.X",
    "^NDX":  "$NDX.X",
    "^RUT":  "$RUT.X",
    "^DJI":  "$DJI.X",
    "^OEX":  "$OEX.X",
}

# yfinance interval string → schwabdev price_history kwargs
_FREQ_MAP: dict[str, dict] = {
    "1d":  dict(frequencyType="daily",   frequency=1),
    "1wk": dict(frequencyType="weekly",  frequency=1),
    "1mo": dict(frequencyType="monthly", frequency=1),
    "1h":  dict(frequencyType="minute",  frequency=60),
    "30m": dict(frequencyType="minute",  frequency=30),
    "15m": dict(frequencyType="minute",  frequency=15),
    "5m":  dict(frequencyType="minute",  frequency=5),
    "1m":  dict(frequencyType="minute",  frequency=1),
}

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

_DATA_ROOT = Path("data")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_ticker(ticker: str) -> str:
    """Sanitise ticker for use as a directory / filename component."""
    return ticker.replace("^", "").replace("$", "").replace("/", "_").replace(".", "_").upper()


def _cache_path(ticker: str, start: str, end: str, interval: str) -> Path:
    safe  = _safe_ticker(ticker)
    label = _INTERVAL_LABEL.get(interval, interval)
    return _DATA_ROOT / safe / f"{safe}_{label}_{start}_to_{end}.parquet"


def _parse_candles(candles: list[dict]) -> pd.DataFrame:
    """Convert a Schwab candles list into a normalised OHLCV DataFrame."""
    df = pd.DataFrame(candles)
    df.index = (
        pd.to_datetime(df["datetime"], unit="ms", utc=True)
        .dt.tz_localize(None)
        .normalize()
    )
    df.index.name = "date"
    df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    return df


def _needs_yf_fallback(ticker: str) -> bool:
    """Return True if ticker should be fetched via yfinance instead of Schwab."""
    return ticker.startswith("^") and ticker not in _SYMBOL_MAP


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
    Load OHLCV data for `ticker` via Schwab (schwabdev), with transparent local caching.

    Falls back to yfinance for symbols not supported by Schwab (e.g. ^SKEW).

    Parameters
    ----------
    ticker   : Yahoo Finance-style symbol (e.g. '^GSPC', '^VIX', 'SPY').
    start    : Start date as 'YYYY-MM-DD'.  Default '2024-01-01'.
    end      : End date as 'YYYY-MM-DD'.  Defaults to today.
    interval : yfinance-style interval string ('1d', '1wk', '1h', …).  Default '1d'.
    cache    : Enable local parquet cache.  Default True.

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

    # ------------------------------------------------------------------
    # yfinance fallback for unsupported symbols (e.g. ^SKEW)
    # ------------------------------------------------------------------
    if _needs_yf_fallback(ticker):
        warnings.warn(
            f"'{ticker}' has no confirmed Schwab equivalent — falling back to yfinance.",
            stacklevel=2,
        )
        from src.data.yfinance_loader import load_ticker as _yf_load
        return _yf_load(ticker, start=start, end=end, interval=interval, cache=cache)

    # ------------------------------------------------------------------
    # Schwab fetch
    # ------------------------------------------------------------------
    schwab_symbol = _SYMBOL_MAP.get(ticker, ticker)

    if interval not in _FREQ_MAP:
        raise ValueError(
            f"Unsupported interval '{interval}'. "
            f"Supported: {list(_FREQ_MAP.keys())}"
        )
    freq_params = _FREQ_MAP[interval]

    client = _get_client()
    response = client.price_history(
        schwab_symbol,
        startDate=start,
        endDate=end,
        **freq_params,
    )

    if response.status_code != 200:
        raise ValueError(
            f"Schwab API returned {response.status_code} for '{schwab_symbol}': "
            f"{response.text}"
        )

    data = response.json()
    candles = data.get("candles", [])
    if not candles:
        raise ValueError(
            f"Schwab returned no candles for '{schwab_symbol}' "
            f"[{start} → {end}, interval={interval}]"
        )

    df = _parse_candles(candles)

    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)

    return df


def load_spx(
    start: str = "2024-01-01",
    end: str | None = None,
    cache: bool = True,
) -> pd.DataFrame:
    """Convenience wrapper — loads SPX ($SPX.X) daily OHLCV."""
    return load_ticker("^GSPC", start=start, end=end, cache=cache)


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
