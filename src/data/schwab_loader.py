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

First-run OAuth (stdin flow)
----------------------------
  On the first data fetch, the auth URL is printed to the terminal where
  the server was launched. No browser is opened automatically.

  Steps:
    1. Copy the printed URL and open it in your browser
    2. Log in with your Schwab credentials and authorise the app
    3. You will be redirected to https://127.0.0.1?code=...
       (the page will show "connection refused" — that is expected)
    4. Copy the full URL from the browser address bar
    5. Paste it into the terminal prompt and press Enter

  After that, tokens are saved to tokens.db and auto-refreshed silently.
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
_TOKEN_FILE = "~/.schwabdev/tokens.db"

# ---------------------------------------------------------------------------
# stdin-based OAuth handler — printed to the terminal, no browser auto-open
# ---------------------------------------------------------------------------

def _stdin_auth(auth_url: str) -> str:
    """
    Custom auth handler passed to schwabdev as call_on_auth.

    Prints the Schwab login URL to the terminal and reads the redirected
    callback URL from stdin. No browser is opened automatically.

    Args:
        auth_url: The Schwab OAuth authorisation URL to open in a browser.

    Returns:
        The full redirect URL pasted by the user (contains the auth code).
    """
    print("\n" + "=" * 70)
    print("[Schwab Auth] Authentication required.")
    print("  1. Open this URL in your browser:\n")
    print(f"     {auth_url}\n")
    print("  2. Log in and authorise the app.")
    print("  3. You will be redirected to https://127.0.0.1?code=...")
    print('     (The page shows "connection refused" — that is expected.)')
    print("  4. Copy the full URL from the address bar and paste it below.")
    print("=" * 70)
    callback = input("\n[Schwab Auth] Paste the redirect URL here: ").strip()
    print()
    return callback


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
        _client = Client(
            _API_KEY,
            _APP_SECRET,
            tokens_db=_TOKEN_FILE,
            call_on_auth=_stdin_auth,
        )
    return _client


# ---------------------------------------------------------------------------
# Symbol and frequency mapping tables
# ---------------------------------------------------------------------------

# Yahoo Finance symbol → Schwab symbol.
# Symbols NOT in this map that start with "^" will fall back to yfinance.
_SYMBOL_MAP: dict[str, str] = {
    "^GSPC": "$SPX",
    "^SPX":  "$SPX",
    "^VIX":  "$VIX",
    "^NDX":  "$NDX",
    "^RUT":  "$RUT",
    "^DJI":  "$DJI",
    "^OEX":  "$OEX",
}

# yfinance interval string → schwabdev price_history kwargs
# periodType must be set explicitly — Schwab defaults to "day" which only
# accepts frequencyType="minute", causing 400 errors for daily/weekly/monthly.
_FREQ_MAP: dict[str, dict] = {
    "1d":  dict(periodType="year",  frequencyType="daily",   frequency=1),
    "1wk": dict(periodType="year",  frequencyType="weekly",  frequency=1),
    "1mo": dict(periodType="year",  frequencyType="monthly", frequency=1),
    "1h":  dict(periodType="day",   frequencyType="minute",  frequency=60),
    "30m": dict(periodType="day",   frequencyType="minute",  frequency=30),
    "15m": dict(periodType="day",   frequencyType="minute",  frequency=15),
    "5m":  dict(periodType="day",   frequencyType="minute",  frequency=5),
    "1m":  dict(periodType="day",   frequencyType="minute",  frequency=1),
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
        .dt.tz_convert(None)
        .dt.normalize()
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

    # Schwab API requires dates as milliseconds since epoch
    start_ms = int(pd.Timestamp(start).timestamp() * 1000)
    end_ms   = int(pd.Timestamp(end).timestamp() * 1000)

    client = _get_client()
    response = client.price_history(
        schwab_symbol,
        startDate=start_ms,
        endDate=end_ms,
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
