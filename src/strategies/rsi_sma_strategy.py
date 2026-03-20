"""
RSI Crossover + 20-period SMA Filter Strategy
==============================================

Entry  : RSI crosses UP through `rsi_entry_level` AND close > SMA(sma_period)
Exit   : RSI crosses DOWN through `rsi_exit_level`
Bias   : Long-only; flat otherwise.

Default levels use the RSI midline (50/50), giving a momentum crossover signal:
  - Buy when RSI crosses 50 upward while price is above SMA20 (trend confirmed)
  - Sell when RSI crosses 50 downward (momentum exhausted)

RSI 30/70 extreme levels are avoided for daily SPX data — the index rarely
reaches those extremes, yielding too few trades to be meaningful.

Cost model (deducted on EVERY trade action — entry and exit separately)
-----------------------------------------------------------------------
  Exchange fee : 0.10% of trade value  (fee=0.001)
  Slippage     : 0.05% of trade value  (slippage=0.0005)
  Round-trip   : 0.30% total
"""

from __future__ import annotations

import pandas as pd
import ta.momentum as tam
import ta.trend as tat

from .base_strategy import BaseStrategy


class RSISMAStrategy(BaseStrategy):
    """
    RSI Crossover + SMA Filter strategy.

    Tunable parameters (optimised by the walk-forward engine)
    ---------------------------------------------------------
    rsi_period      : RSI look-back window.                   Default 14.
    rsi_entry_level : RSI crosses UP through → BUY.           Default 50.
    rsi_exit_level  : RSI crosses DOWN through → SELL/EXIT.   Default 50.

    Fixed parameters
    ----------------
    sma_period : SMA trend filter window. Default 20 (not grid-searched).
    """

    DEFAULT_PARAMS: dict = dict(
        rsi_period=14,
        rsi_entry_level=50.0,
        rsi_exit_level=50.0,
        sma_period=20,
    )

    def generate_signals(
        self,
        prices: pd.DataFrame,
        rsi_period: int = 14,
        rsi_entry_level: float = 50.0,
        rsi_exit_level: float = 50.0,
        sma_period: int = 20,
    ) -> pd.DataFrame:
        """
        Append RSI, SMA, and signal columns to `prices`.

        Signal column values:
            +1  RSI crosses up through rsi_entry_level AND close > SMA  → BUY
            -1  RSI crosses down through rsi_exit_level                 → EXIT
             0  no action
        """
        df = prices.copy()
        close = df["close"]

        df["rsi"] = tam.RSIIndicator(close=close, window=rsi_period).rsi()
        df["sma"] = tat.SMAIndicator(close=close, window=sma_period).sma_indicator()
        df["rsi_prev"] = df["rsi"].shift(1)

        buy = (
            (df["rsi"] >= rsi_entry_level)
            & (df["rsi_prev"] < rsi_entry_level)
            & (close > df["sma"])
        )
        sell = (
            (df["rsi"] <= rsi_exit_level)
            & (df["rsi_prev"] > rsi_exit_level)
        )

        df["signal"] = 0
        df.loc[buy, "signal"] = 1
        df.loc[sell, "signal"] = -1

        return df.dropna(subset=["rsi", "sma"])

    def run_backtest(
        self,
        prices: pd.DataFrame,
        fee: float = BaseStrategy.FEE,
        slippage: float = BaseStrategy.SLIPPAGE,
        rsi_period: int = 14,
        rsi_entry_level: float = 50.0,
        rsi_exit_level: float = 50.0,
        sma_period: int = 20,
    ) -> tuple[pd.Series, pd.Series]:
        """
        Vectorised backtest with per-trade cost deduction.

        fee + slippage are deducted independently on entry AND on exit,
        matching the 0.10% + 0.05% = 0.15% per-action requirement.

        Returns
        -------
        equity  : pd.Series  cumulative equity starting at 1.0
        returns : pd.Series  daily net returns
        """
        df = self.generate_signals(
            prices,
            rsi_period=rsi_period,
            rsi_entry_level=rsi_entry_level,
            rsi_exit_level=rsi_exit_level,
            sma_period=sma_period,
        )
        if df.empty:
            empty = pd.Series(dtype=float)
            return empty, empty

        position = _build_positions(df["signal"])

        daily_mkt = df["close"].pct_change().fillna(0.0)
        strat_returns = daily_mkt * position

        # Deduct cost on every position change (entry and exit are separate actions)
        cost_per_action = fee + slippage
        transitions = position.diff().abs().fillna(0.0)
        strat_returns = strat_returns - transitions * cost_per_action

        equity = (1.0 + strat_returns).cumprod()
        equity.name = "equity"
        strat_returns.name = "returns"

        return equity, strat_returns


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _build_positions(signal: pd.Series) -> pd.Series:
    """
    Convert a sparse signal series into a continuous position series.

    +1 signal → enter long; -1 signal → go flat; 0 → carry previous state.
    """
    pos = pd.Series(0.0, index=signal.index)
    in_position = False
    for i, val in enumerate(signal):
        if not in_position and val == 1:
            in_position = True
        elif in_position and val == -1:
            in_position = False
        pos.iloc[i] = 1.0 if in_position else 0.0
    return pos
