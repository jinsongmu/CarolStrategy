"""
CBOE SKEW Contrarian Strategy
===============================

Uses the CBOE SKEW Index (^SKEW) as an options-sentiment proxy to generate
contrarian entry/exit signals on any underlying.

Background
----------
The CBOE SKEW Index measures the implied volatility differential between OTM puts
and ATM options on the S&P 500.  A high SKEW reading means market participants are
paying a significant premium for OTM put protection — i.e., they are fearful of a
tail event.  Historically, extreme SKEW readings have been *contrarian bullish*:
when the crowd is most afraid, drawdowns tend to be short-lived.

Signal logic
------------
  Z-score of SKEW (rolling ``skew_window``-day window):

  Z ≥ z_entry  → 100% long  (extreme fear → contrarian buy)
  z_exit < Z < z_entry → hold current position (no change)
  Z ≤ z_exit   →   0% long  (complacency / mean reversion → flat)

Cost model
----------
Fee + slippage deducted proportionally on every position SIZE CHANGE,
identical to the VIX regime strategy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def run_skew_contrarian_backtest(
    prices: pd.DataFrame,
    skew: pd.DataFrame,
    skew_window: int = 60,
    z_entry: float = 1.5,
    z_exit: float = 0.0,
    fee: float = 0.0010,
    slippage: float = 0.0005,
) -> tuple[pd.Series, pd.Series]:
    """
    Simulate the SKEW contrarian strategy on `prices`.

    Parameters
    ----------
    prices       : Daily OHLCV, indexed by date.  Must have 'close'.
    skew         : Daily ^SKEW data, indexed by date.  Must have 'close'.
    skew_window  : Rolling window (days) for Z-score normalisation.  Default 60.
    z_entry      : Z-score above which we go long.  Default 1.5.
    z_exit       : Z-score below which we go flat.  Default 0.0.
    fee          : Exchange fee fraction per position-size unit traded.  Default 0.001.
    slippage     : Slippage fraction per position-size unit traded.  Default 0.0005.

    Returns
    -------
    equity  : pd.Series  cumulative equity starting at 1.0
    returns : pd.Series  daily net returns
    """
    skew_close = skew["close"].reindex(prices.index).ffill()

    # Rolling Z-score of SKEW
    skew_roll_mean = skew_close.rolling(skew_window, min_periods=skew_window // 2).mean()
    skew_roll_std  = skew_close.rolling(skew_window, min_periods=skew_window // 2).std()
    z_score = (skew_close - skew_roll_mean) / skew_roll_std.replace(0, np.nan)
    z_score = z_score.fillna(0.0)

    # Build target position via stateful loop (entry/exit hysteresis)
    position = pd.Series(0.0, index=prices.index)
    current_pos = 0.0
    for date, z in z_score.items():
        if z >= z_entry:
            current_pos = 1.0
        elif z <= z_exit:
            current_pos = 0.0
        # else: hold current position
        position[date] = current_pos

    daily_mkt = prices["close"].pct_change().fillna(0.0)
    strat_returns = daily_mkt * position

    cost_per_unit = fee + slippage
    transitions = position.diff().abs().fillna(0.0)
    strat_returns = strat_returns - transitions * cost_per_unit

    equity = (1.0 + strat_returns).cumprod()
    equity.name = "skew_contrarian_equity"
    strat_returns.name = "returns"

    return equity, strat_returns


def build_zscore_series(
    skew: pd.DataFrame,
    prices_index: pd.DatetimeIndex,
    skew_window: int,
    z_entry: float,
    z_exit: float,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Return (z_score, skew_aligned, position_series) aligned to prices_index.
    Used for the regime timeline chart.
    """
    skew_close = skew["close"].reindex(prices_index).ffill()
    skew_roll_mean = skew_close.rolling(skew_window, min_periods=skew_window // 2).mean()
    skew_roll_std  = skew_close.rolling(skew_window, min_periods=skew_window // 2).std()
    z_score = (skew_close - skew_roll_mean) / skew_roll_std.replace(0, np.nan)
    z_score = z_score.fillna(0.0)

    position = pd.Series(0.0, index=prices_index)
    current_pos = 0.0
    for date, z in z_score.items():
        if z >= z_entry:
            current_pos = 1.0
        elif z <= z_exit:
            current_pos = 0.0
        position[date] = current_pos

    return z_score, skew_close, position
