"""
Base types for the signal layer.

Signal        — dataclass holding indicator values + a decision for one bar.
DecisionSignal — the three possible trading decisions.
BaseSignalGenerator — abstract interface every signal generator must implement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd


DecisionSignal = Literal["SELL_PREMIUM", "BUY_PREMIUM", "NEUTRAL"]


@dataclass
class Signal:
    """
    Indicator snapshot for a single entry bar.

    All fields are optional so callers can populate only what they need.
    `decision` is the final trading directive derived from the indicator values.
    """

    rsi: float | None = None
    adx: float | None = None
    ema_cross: Literal["bullish", "bearish", "neutral"] | None = None
    atr: float | None = None
    vwap: float | None = None
    bb_upper: float | None = None
    bb_lower: float | None = None
    bb_mid: float | None = None
    decision: DecisionSignal = "NEUTRAL"

    @classmethod
    def from_dict(cls, d: dict) -> "Signal":
        """Build a Signal from a plain dict (e.g. DailySnapshot.signals)."""
        known = {k for k in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


class BaseSignalGenerator(ABC):
    """Abstract base class for all signal generators."""

    @abstractmethod
    def compute(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Compute indicator columns and append them to `prices`.

        Parameters
        ----------
        prices : pd.DataFrame
            Intraday OHLCV DataFrame indexed by datetime.
            Must contain columns: open, high, low, close.
            volume is optional (used for VWAP if present and non-NaN).

        Returns
        -------
        pd.DataFrame
            Same index as `prices` with additional indicator columns:
            ema_fast, ema_slow, rsi, bb_upper, bb_mid, bb_lower,
            atr, adx, vwap (if volume available).
        """

    @abstractmethod
    def daily_signals(
        self,
        prices: pd.DataFrame,
        entry_time: str = "09:45",
    ) -> pd.DataFrame:
        """
        Extract one signal row per trading day at `entry_time`.

        Parameters
        ----------
        prices : pd.DataFrame
            Intraday OHLCV DataFrame (or output of compute()).
        entry_time : str
            Time-of-day to sample, as 'HH:MM'.

        Returns
        -------
        pd.DataFrame
            Indexed by date (pd.Timestamp, normalised), one row per day.
            Columns: rsi, adx, ema_cross, atr, vwap, bb_upper, bb_mid,
            bb_lower, decision.
        """
