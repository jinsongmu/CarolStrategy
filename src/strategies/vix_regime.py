"""
VIX Regime Switcher Strategy
==============================

Rotates SPX (or any ticker) exposure based on real-time VIX level:

  VIX < vix_low              → 100% long  (low-vol, risk-on)
  vix_low ≤ VIX < vix_high   →  50% long  (elevated vol, defensive)
  VIX ≥ vix_high             →   0% long  (spike, risk-off / cash)

Cost model
----------
Fee + slippage are deducted proportionally on every position SIZE CHANGE.
Going from 100% → 50% (−0.50 units) costs the same as half a round-trip.
Going from 100% → 0%  (−1.00 units) costs a full round-trip.
"""

from __future__ import annotations

import pandas as pd


def run_vix_regime_backtest(
    prices: pd.DataFrame,
    vix: pd.DataFrame,
    vix_low: float = 15.0,
    vix_high: float = 25.0,
    fee: float = 0.0010,
    slippage: float = 0.0005,
) -> tuple[pd.Series, pd.Series]:
    """
    Simulate the VIX regime switcher on `prices`.

    Parameters
    ----------
    prices   : Daily OHLCV, indexed by date. Must have 'close'.
    vix      : Daily ^VIX data, indexed by date. Must have 'close'.
    vix_low  : VIX threshold below which position = 1.0. Default 15.
    vix_high : VIX threshold at or above which position = 0.0. Default 25.
    fee      : Exchange fee fraction per position-size unit traded. Default 0.001.
    slippage : Slippage fraction per position-size unit traded. Default 0.0005.

    Returns
    -------
    equity  : pd.Series  cumulative equity starting at 1.0
    returns : pd.Series  daily net returns
    """
    vix_close = vix["close"].reindex(prices.index).ffill()

    # Build target position series (1.0 / 0.5 / 0.0)
    position = pd.Series(0.0, index=prices.index)
    position[vix_close < vix_low] = 1.0
    position[(vix_close >= vix_low) & (vix_close < vix_high)] = 0.5

    daily_mkt = prices["close"].pct_change().fillna(0.0)
    strat_returns = daily_mkt * position

    # Cost proportional to the absolute size of the position change
    cost_per_unit = fee + slippage
    transitions = position.diff().abs().fillna(0.0)
    strat_returns = strat_returns - transitions * cost_per_unit

    equity = (1.0 + strat_returns).cumprod()
    equity.name = "vix_regime_equity"
    strat_returns.name = "returns"

    return equity, strat_returns


def build_regime_series(
    prices: pd.DataFrame,
    vix: pd.DataFrame,
    vix_low: float,
    vix_high: float,
) -> pd.Series:
    """
    Return a Series indexed by date with regime labels:
        'Low'  (VIX < vix_low)
        'Mid'  (vix_low ≤ VIX < vix_high)
        'High' (VIX ≥ vix_high)
    Used for the regime timeline chart.
    """
    vix_close = vix["close"].reindex(prices.index).ffill()
    regime = pd.Series("High", index=prices.index)
    regime[vix_close < vix_low] = "Low"
    regime[(vix_close >= vix_low) & (vix_close < vix_high)] = "Mid"
    return regime
