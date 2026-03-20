"""
DataAligner — joins options chain snapshots with price bars and signal values
into a unified DailySnapshot for consumption by the backtesting engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .optionsdx_loader import filter_0dte, get_chain_at
from .price_loader import extract_price_from_chain, get_bar_at


@dataclass
class DailySnapshot:
    """Unified view of one trading day at entry time."""

    date: pd.Timestamp
    entry_time: str                    # e.g. "09:45"
    spx_price: float
    chain: pd.DataFrame                # 0DTE options chain at entry_time
    signals: dict[str, Any] = field(default_factory=dict)
    is_valid: bool = True
    invalid_reason: str = ""


class DataAligner:
    """
    Aligns OptionsDx chain snapshots with the underlying price series and
    (optionally) pre-computed signal values for each trading day.

    Parameters
    ----------
    entry_time : str
        Intraday entry time as 'HH:MM' (ET). Default '09:45'.
    chain_tolerance_minutes : float
        Max gap allowed when matching chain snapshot to entry_time.
    price_tolerance_minutes : float
        Max gap allowed when matching price bar to entry_time.
    price_freq : str
        Frequency for resampling the extracted price series.
    """

    def __init__(
        self,
        entry_time: str = "09:45",
        chain_tolerance_minutes: float = 5.0,
        price_tolerance_minutes: float = 5.0,
        price_freq: str = "1min",
    ) -> None:
        self.entry_time = entry_time
        self.chain_tolerance_minutes = chain_tolerance_minutes
        self.price_tolerance_minutes = price_tolerance_minutes
        self.price_freq = price_freq

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_snapshots(
        self,
        options_df: pd.DataFrame,
        signals_df: pd.DataFrame | None = None,
    ) -> list[DailySnapshot]:
        """
        Build a DailySnapshot for every unique trading date in `options_df`.

        Parameters
        ----------
        options_df : pd.DataFrame
            Long-format options data from optionsdx_loader.load_optionsdx.
            Should already include all expirations; 0DTE filtering is applied
            internally per day.
        signals_df : pd.DataFrame or None
            Optional DataFrame indexed by date (pd.Timestamp, normalised)
            with signal columns (e.g. rsi, adx, ema_cross).  When provided,
            each snapshot's `signals` dict is populated from the matching row.

        Returns
        -------
        list[DailySnapshot]
            One snapshot per trading date, sorted chronologically.
            Invalid days (missing data, wide gaps) are included with
            `is_valid=False` so callers can log/inspect them.
        """
        prices = extract_price_from_chain(options_df, freq=self.price_freq)
        entry_hours = _time_str_to_hours(self.entry_time)
        dates = sorted(options_df["quote_date"].dropna().unique())

        snapshots: list[DailySnapshot] = []
        for date in dates:
            snap = self._build_one(
                options_df, prices, date, entry_hours, signals_df
            )
            snapshots.append(snap)

        return snapshots

    def build_snapshot(
        self,
        options_df: pd.DataFrame,
        date: str | pd.Timestamp,
        signals: dict[str, Any] | None = None,
    ) -> DailySnapshot:
        """
        Build a single DailySnapshot for `date`.

        Convenience wrapper for one-off usage or testing.
        """
        prices = extract_price_from_chain(options_df, freq=self.price_freq)
        entry_hours = _time_str_to_hours(self.entry_time)
        ts = pd.Timestamp(date).normalize()
        return self._build_one(options_df, prices, ts, entry_hours,
                               signals_df=None, override_signals=signals)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_one(
        self,
        options_df: pd.DataFrame,
        prices: pd.DataFrame,
        date: pd.Timestamp,
        entry_hours: float,
        signals_df: pd.DataFrame | None,
        override_signals: dict | None = None,
    ) -> DailySnapshot:
        date_str = date.strftime("%Y-%m-%d")

        # --- chain snapshot ---
        try:
            chain_raw = get_chain_at(
                options_df, date_str, entry_hours,
                tolerance_minutes=self.chain_tolerance_minutes,
            )
            chain_0dte = filter_0dte(chain_raw)
        except ValueError as exc:
            return DailySnapshot(
                date=date,
                entry_time=self.entry_time,
                spx_price=float("nan"),
                chain=pd.DataFrame(),
                is_valid=False,
                invalid_reason=str(exc),
            )

        if chain_0dte.empty:
            return DailySnapshot(
                date=date,
                entry_time=self.entry_time,
                spx_price=float("nan"),
                chain=pd.DataFrame(),
                is_valid=False,
                invalid_reason="No 0DTE options found for this date",
            )

        # --- ATM completeness check ---
        spx_price = chain_0dte["underlying_last"].iloc[0]
        atm_ok = _has_atm_strikes(chain_0dte, spx_price)
        if not atm_ok:
            return DailySnapshot(
                date=date,
                entry_time=self.entry_time,
                spx_price=spx_price,
                chain=chain_0dte,
                is_valid=False,
                invalid_reason="Missing ATM strikes near current price",
            )

        # --- price bar ---
        entry_dt = pd.Timestamp(f"{date_str} {self.entry_time}:00")
        try:
            bar = get_bar_at(prices, entry_dt,
                             tolerance_minutes=self.price_tolerance_minutes)
            spx_price = float(bar["close"])
        except ValueError:
            # fall back to underlying_last from the chain
            pass

        # --- signals ---
        signals: dict[str, Any] = {}
        if override_signals:
            signals = dict(override_signals)
        elif signals_df is not None and date in signals_df.index:
            signals = signals_df.loc[date].to_dict()

        return DailySnapshot(
            date=date,
            entry_time=self.entry_time,
            spx_price=spx_price,
            chain=chain_0dte,
            signals=signals,
            is_valid=True,
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _time_str_to_hours(time_str: str) -> float:
    """Convert 'HH:MM' to fractional hours (e.g. '09:45' -> 9.75)."""
    h, m = map(int, time_str.split(":"))
    return h + m / 60.0


def _has_atm_strikes(chain: pd.DataFrame, price: float, pct: float = 0.02) -> bool:
    """
    Return True if the chain contains at least one strike within `pct` of
    `price` for both calls and puts.
    """
    lower, upper = price * (1 - pct), price * (1 + pct)
    near = chain[chain["strike"].between(lower, upper)]
    has_call = (near["option_type"] == "call").any()
    has_put = (near["option_type"] == "put").any()
    return bool(has_call and has_put)
