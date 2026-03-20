"""
TechnicalSignals — computes entry signals on SPX intraday OHLCV bars.

Uses the `ta` library (https://technical-analysis-library-in-python.readthedocs.io).

Indicators
----------
ema_fast / ema_slow  : EMA 9 / EMA 21  — trend direction
rsi                  : RSI 14           — momentum / overbought/oversold
bb_upper/mid/lower   : Bollinger Bands 20,2 — mean-reversion range
atr                  : ATR 14           — volatility / strike width sizing
adx                  : ADX 14           — trending vs ranging regime
vwap                 : VWAP             — intraday anchor (requires volume)

Decision rules (configurable via constructor params)
-----------------------------------------------------
SELL_PREMIUM : ADX < adx_threshold (ranging) AND rsi_oversold < RSI < rsi_overbought
BUY_PREMIUM  : not used in current strategies (reserved)
NEUTRAL      : everything else
"""

from __future__ import annotations

import pandas as pd

import ta.momentum as tam
import ta.trend as tat
import ta.volatility as tav
import ta.volume as tavol

from .base_signal import BaseSignalGenerator, DecisionSignal


class TechnicalSignals(BaseSignalGenerator):
    """
    Computes technical indicators using the `ta` library and derives a daily
    trading decision signal (SELL_PREMIUM / BUY_PREMIUM / NEUTRAL).

    Parameters
    ----------
    ema_fast : int
        Fast EMA window. Default 9.
    ema_slow : int
        Slow EMA window. Default 21.
    rsi_period : int
        RSI look-back period. Default 14.
    rsi_oversold : float
        RSI threshold below which market is considered oversold. Default 35.
    rsi_overbought : float
        RSI threshold above which market is considered overbought. Default 65.
    bb_window : int
        Bollinger Bands look-back window. Default 20.
    bb_std : float
        Bollinger Bands standard-deviation multiplier. Default 2.
    atr_period : int
        ATR look-back period. Default 14.
    adx_period : int
        ADX look-back period. Default 14.
    adx_threshold : float
        ADX below this value = ranging market → SELL_PREMIUM condition met.
        Default 20.
    """

    def __init__(
        self,
        ema_fast: int = 9,
        ema_slow: int = 21,
        rsi_period: int = 14,
        rsi_oversold: float = 35.0,
        rsi_overbought: float = 65.0,
        bb_window: int = 20,
        bb_std: float = 2.0,
        atr_period: int = 14,
        adx_period: int = 14,
        adx_threshold: float = 20.0,
    ) -> None:
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.bb_window = bb_window
        self.bb_std = bb_std
        self.atr_period = atr_period
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Append indicator columns to `prices` and return the enriched DataFrame.

        Input columns required: open, high, low, close.
        volume is optional — VWAP is computed only when volume is present
        and contains at least one non-NaN value.
        """
        df = prices.copy()
        close = df["close"]
        high = df["high"]
        low = df["low"]

        # EMA
        df["ema_fast"] = tat.EMAIndicator(close=close, window=self.ema_fast).ema_indicator()
        df["ema_slow"] = tat.EMAIndicator(close=close, window=self.ema_slow).ema_indicator()

        # RSI
        df["rsi"] = tam.RSIIndicator(close=close, window=self.rsi_period).rsi()

        # Bollinger Bands
        bb = tav.BollingerBands(close=close, window=self.bb_window, window_dev=self.bb_std)
        df["bb_upper"] = bb.bollinger_hband()
        df["bb_mid"] = bb.bollinger_mavg()
        df["bb_lower"] = bb.bollinger_lband()

        # ATR
        df["atr"] = tav.AverageTrueRange(
            high=high, low=low, close=close, window=self.atr_period
        ).average_true_range()

        # ADX
        df["adx"] = tat.ADXIndicator(
            high=high, low=low, close=close, window=self.adx_period
        ).adx()

        # VWAP — only when volume is available
        volume = df.get("volume")
        if volume is not None and volume.notna().any():
            df["vwap"] = tavol.VolumeWeightedAveragePrice(
                high=high, low=low, close=close, volume=volume
            ).volume_weighted_average_price()
        else:
            df["vwap"] = float("nan")

        return df

    def daily_signals(
        self,
        prices: pd.DataFrame,
        entry_time: str = "09:45",
    ) -> pd.DataFrame:
        """
        Extract one signal row per trading day at `entry_time`.

        If indicator columns are not yet present, `compute()` is called first.
        If a given day has no bar at `entry_time`, that day is skipped with a
        warning — it will appear as missing in the resulting DataFrame.

        Returns a DataFrame indexed by normalised date (midnight Timestamp)
        with columns: ema_fast, ema_slow, rsi, bb_upper, bb_mid, bb_lower,
        atr, adx, vwap, ema_cross, decision.
        """
        if "rsi" not in prices.columns:
            prices = self.compute(prices)

        target_time = pd.Timestamp("1970-01-01 " + entry_time).time()
        rows = []

        for date, group in prices.groupby(prices.index.normalize()):
            bar = _nearest_bar(group, target_time)
            if bar is None:
                continue

            ema_cross = _ema_cross(bar.get("ema_fast"), bar.get("ema_slow"))
            decision = self._decision(bar.get("rsi"), bar.get("adx"), ema_cross)

            rows.append(
                {
                    "date": pd.Timestamp(date).normalize(),
                    "ema_fast": bar.get("ema_fast"),
                    "ema_slow": bar.get("ema_slow"),
                    "rsi": bar.get("rsi"),
                    "bb_upper": bar.get("bb_upper"),
                    "bb_mid": bar.get("bb_mid"),
                    "bb_lower": bar.get("bb_lower"),
                    "atr": bar.get("atr"),
                    "adx": bar.get("adx"),
                    "vwap": bar.get("vwap"),
                    "ema_cross": ema_cross,
                    "decision": decision,
                }
            )

        if not rows:
            return pd.DataFrame()

        result = pd.DataFrame(rows).set_index("date")
        result.index.name = "date"
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _decision(
        self,
        rsi: float | None,
        adx: float | None,
        ema_cross: str | None,
    ) -> DecisionSignal:
        """
        Derive SELL_PREMIUM / BUY_PREMIUM / NEUTRAL from indicator values.

        SELL_PREMIUM: market is ranging (ADX < threshold) AND RSI is in the
            neutral zone (not extended in either direction).
        NEUTRAL: everything else (trending, extended RSI, missing data).
        """
        if rsi is None or adx is None:
            return "NEUTRAL"

        ranging = adx < self.adx_threshold
        rsi_neutral = self.rsi_oversold < rsi < self.rsi_overbought

        if ranging and rsi_neutral:
            return "SELL_PREMIUM"

        return "NEUTRAL"


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _nearest_bar(group: pd.DataFrame, target_time) -> dict | None:
    """Return the row in `group` whose time is closest to `target_time`."""
    if group.empty:
        return None

    times = group.index.time
    deltas = [abs(_time_delta_seconds(t, target_time)) for t in times]
    idx = min(range(len(deltas)), key=lambda i: deltas[i])
    return group.iloc[idx].to_dict()


def _time_delta_seconds(a, b) -> float:
    """Signed difference in seconds between two time objects."""
    return (
        (a.hour - b.hour) * 3600
        + (a.minute - b.minute) * 60
        + (a.second - b.second)
    )


def _ema_cross(ema_fast: float | None, ema_slow: float | None) -> str:
    """Return 'bullish', 'bearish', or 'neutral' based on EMA relationship."""
    if ema_fast is None or ema_slow is None:
        return "neutral"
    if ema_fast > ema_slow:
        return "bullish"
    if ema_fast < ema_slow:
        return "bearish"
    return "neutral"
