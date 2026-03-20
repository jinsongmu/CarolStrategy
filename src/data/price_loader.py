"""
SPX/SPY price loader.

Derives a 1-minute OHLCV price series from the UNDERLYING_LAST column
embedded in an OptionsDx DataFrame. Each unique (quote_date, quote_readtime)
timestamp yields one bar; we resample to the requested frequency.

If a standalone OHLCV CSV is available it can be loaded directly via
load_price_csv().
"""

import pandas as pd
from pathlib import Path


def extract_price_from_chain(
    df: pd.DataFrame,
    freq: str = "1min",
) -> pd.DataFrame:
    """
    Derive an OHLCV price series from the underlying_last column of an
    OptionsDx long-format DataFrame.

    Each unique timestamp is treated as a close-price tick; the series is
    resampled to `freq` to produce O/H/L/C bars (volume is not available
    from this source and is left as NaN).

    Parameters
    ----------
    df : pd.DataFrame
        Long-format options data (output of optionsdx_loader.load_optionsdx).
    freq : str
        Pandas offset alias for resampling (e.g. '1min', '5min', '15min').

    Returns
    -------
    pd.DataFrame
        Indexed by datetime with columns: open, high, low, close.
        Index name: 'datetime'.
    """
    ticks = (
        df[["quote_readtime", "underlying_last"]]
        .drop_duplicates("quote_readtime")
        .dropna(subset=["underlying_last"])
        .set_index("quote_readtime")
        .sort_index()
    )
    ticks.index.name = "datetime"
    ticks = ticks.rename(columns={"underlying_last": "close"})

    ohlcv = ticks["close"].resample(freq).ohlc()
    ohlcv.columns = ["open", "high", "low", "close"]
    ohlcv = ohlcv.dropna(subset=["close"])
    return ohlcv


def load_price_csv(
    path: str | Path,
    datetime_col: str = "datetime",
    freq: str | None = None,
) -> pd.DataFrame:
    """
    Load a standalone OHLCV price CSV file.

    Expected columns (case-insensitive): datetime, open, high, low, close.
    Volume is optional.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file.
    datetime_col : str
        Name of the datetime column in the CSV.
    freq : str or None
        If provided, resample to this frequency after loading.

    Returns
    -------
    pd.DataFrame
        Indexed by datetime with columns: open, high, low, close[, volume].
    """
    df = pd.read_csv(path, parse_dates=[datetime_col])
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={datetime_col.lower(): "datetime"})
    df = df.set_index("datetime").sort_index()

    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Price CSV missing required columns: {missing}")

    if freq:
        df = df.resample(freq).agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna(subset=["close"])

    return df


def get_bar_at(
    prices: pd.DataFrame,
    dt: pd.Timestamp,
    tolerance_minutes: float = 5.0,
) -> pd.Series:
    """
    Return the OHLCV bar closest to `dt`.

    Parameters
    ----------
    prices : pd.DataFrame
        OHLCV DataFrame indexed by datetime.
    dt : pd.Timestamp
        Target datetime.
    tolerance_minutes : float
        Maximum allowed gap in minutes. Raises ValueError if exceeded.

    Returns
    -------
    pd.Series
        Single OHLCV bar (open, high, low, close).
    """
    if prices.empty:
        raise ValueError("Price DataFrame is empty")

    deltas = abs(prices.index - dt)
    nearest_idx = deltas.argmin()
    gap = deltas[nearest_idx].total_seconds() / 60

    if gap > tolerance_minutes:
        raise ValueError(
            f"Nearest bar is {gap:.1f} min away from {dt} "
            f"(tolerance={tolerance_minutes} min)"
        )

    return prices.iloc[nearest_idx]
