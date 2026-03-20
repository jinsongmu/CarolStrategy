"""
OptionsDx CSV loader for SPX/SPY options chain data.

Parses the wide-format OptionsDx layout (one row per strike, with both
call and put columns) and normalises it into a long-format DataFrame
with one row per option leg, plus a helper to filter for 0DTE rows.
"""

import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# Column mapping: raw OptionsDx name -> normalised name
# ---------------------------------------------------------------------------
_COMMON_COLS = {
    "QUOTE_UNIXTIME": "quote_unixtime",
    "QUOTE_READTIME": "quote_readtime",
    "QUOTE_DATE": "quote_date",
    "QUOTE_TIME_HOURS": "quote_time_hours",
    "UNDERLYING_LAST": "underlying_last",
    "EXPIRE_DATE": "expiration",
    "EXPIRE_UNIX": "expire_unix",
    "DTE": "dte",
    "STRIKE": "strike",
    "STRIKE_DISTANCE": "strike_distance",
    "STRIKE_DISTANCE_PCT": "strike_distance_pct",
}

_CALL_COLS = {
    "C_DELTA": "delta",
    "C_GAMMA": "gamma",
    "C_VEGA": "vega",
    "C_THETA": "theta",
    "C_RHO": "rho",
    "C_IV": "iv",
    "C_VOLUME": "volume",
    "C_LAST": "last",
    "C_BID": "bid",
    "C_ASK": "ask",
}

_PUT_COLS = {
    "P_DELTA": "delta",
    "P_GAMMA": "gamma",
    "P_VEGA": "vega",
    "P_THETA": "theta",
    "P_RHO": "rho",
    "P_IV": "iv",
    "P_VOLUME": "volume",
    "P_LAST": "last",
    "P_BID": "bid",
    "P_ASK": "ask",
}


def load_optionsdx(path: str | Path, cache: bool = True) -> pd.DataFrame:
    """
    Load an OptionsDx CSV file and return a normalised long-format DataFrame.

    Parameters
    ----------
    path : str or Path
        Path to the OptionsDx .csv file.
    cache : bool
        If True, write/read a .parquet cache alongside the source file for
        faster subsequent loads.

    Returns
    -------
    pd.DataFrame
        Long-format options data with columns:
        quote_date, quote_readtime, quote_unixtime, quote_time_hours,
        underlying_last, expiration, expire_unix, dte, strike,
        strike_distance, strike_distance_pct,
        option_type, bid, ask, last, volume, iv,
        delta, gamma, vega, theta, rho, mid
    """
    path = Path(path)
    cache_path = path.with_suffix(".parquet")

    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    raw = _read_csv(path)
    long = _to_long(raw)

    if cache:
        long.to_parquet(cache_path, index=False)

    return long


def filter_0dte(df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows where the option expires on the quote date (0DTE)."""
    return df[df["expiration"] == df["quote_date"]].copy()


def get_chain_at(
    df: pd.DataFrame,
    date: str,
    time_hours: float,
    tolerance_minutes: float = 5.0,
) -> pd.DataFrame:
    """
    Return the options chain snapshot closest to `time_hours` on `date`.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format options DataFrame (output of load_optionsdx).
    date : str
        Trading date as 'YYYY-MM-DD'.
    time_hours : float
        Desired time as fractional hours (e.g., 9.75 = 09:45 ET).
    tolerance_minutes : float
        Maximum allowed gap in minutes between the requested time and the
        nearest available snapshot. Raises ValueError if exceeded.

    Returns
    -------
    pd.DataFrame
        Chain snapshot for the specified date/time.
    """
    day = df[df["quote_date"] == pd.Timestamp(date)]
    if day.empty:
        raise ValueError(f"No data for date {date}")

    available = day["quote_time_hours"].unique()
    nearest = available[abs(available - time_hours).argmin()]

    gap_minutes = abs(nearest - time_hours) * 60
    if gap_minutes > tolerance_minutes:
        raise ValueError(
            f"Nearest snapshot is {gap_minutes:.1f} min away from "
            f"{time_hours:.4f}h (tolerance={tolerance_minutes} min)"
        )

    return day[day["quote_time_hours"] == nearest].copy()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> pd.DataFrame:
    """Read raw OptionsDx CSV, stripping whitespace from column names."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def _to_long(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert wide-format (one row per strike) to long-format (one row per leg)."""
    common = raw.rename(columns=_COMMON_COLS)[list(_COMMON_COLS.values())].copy()

    # Parse dates
    common["quote_date"] = pd.to_datetime(common["quote_date"]).dt.normalize()
    common["expiration"] = pd.to_datetime(common["expiration"]).dt.normalize()
    common["quote_readtime"] = pd.to_datetime(common["quote_readtime"])

    # Numeric coerce
    for col in ["underlying_last", "strike", "dte", "strike_distance",
                "strike_distance_pct", "quote_time_hours"]:
        common[col] = pd.to_numeric(common[col], errors="coerce")

    calls = _extract_legs(raw, common, _CALL_COLS, "call")
    puts = _extract_legs(raw, common, _PUT_COLS, "put")

    long = pd.concat([calls, puts], ignore_index=True)
    long["mid"] = (long["bid"] + long["ask"]) / 2
    return long


def _extract_legs(
    raw: pd.DataFrame,
    common: pd.DataFrame,
    col_map: dict,
    option_type: str,
) -> pd.DataFrame:
    """Build a legs DataFrame for one option type (call or put)."""
    available = {k: v for k, v in col_map.items() if k in raw.columns}
    legs = raw[list(available.keys())].rename(columns=available).copy()

    for col in ["bid", "ask", "last", "volume", "iv",
                "delta", "gamma", "vega", "theta", "rho"]:
        if col in legs.columns:
            legs[col] = pd.to_numeric(legs[col], errors="coerce")

    legs = pd.concat([common.reset_index(drop=True),
                      legs.reset_index(drop=True)], axis=1)
    legs["option_type"] = option_type
    return legs
