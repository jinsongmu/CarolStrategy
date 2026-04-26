"""
Composite Equity Strategy
==========================

A configurable long-only strategy that combines a primary momentum indicator
with optional trend and regime filters.

Primary indicators (pick one):
  RSI       — RSI crossover (entry/exit levels)
  MACD      — MACD line vs signal line crossover
  ROC       — Rate of Change threshold crossover
  BB_PCT    — Bollinger Band %B level crossover

Trend filter (optional):
  SMA / EMA — only enter when close is above the moving average

Regime filter (optional):
  VIX_THRESHOLD — only enter when VIX < threshold
  ADX           — only enter when ADX < threshold (ranging market)

Cost model matches all other strategies in this project:
  fee = 0.10%, slippage = 0.05% per action (0.30% round-trip).
"""

from __future__ import annotations

import pandas as pd
import ta.momentum as tam
import ta.trend as tat
import ta.volatility as tav
import ta.volume as tavol

from .base_strategy import BaseStrategy


def run_composite_backtest(
    prices: pd.DataFrame,
    config: dict,
    vix: pd.DataFrame | None = None,
    fee: float = BaseStrategy.FEE,
    slippage: float = BaseStrategy.SLIPPAGE,
    initial_capital: float = 1.0,
) -> tuple[pd.Series, pd.Series]:
    """
    Simulate the composite strategy defined by *config* on *prices*.

    Uses an explicit share-based dollar simulation:
      - On entry: deduct transaction cost from balance, buy as many shares as
        the remaining balance allows. You cannot invest more than you have.
      - While holding: balance = shares × current close (marks to market daily).
      - On exit: sell all shares, deduct transaction cost from proceeds.
      - Balance floor: if balance reaches $0 no further trades are placed.

    Parameters
    ----------
    prices          : Daily OHLCV DataFrame (columns: open, high, low, close, volume).
    config          : Configuration dict produced by ``suggest_equity_config``.
    vix             : Daily ^VIX DataFrame with a 'close' column. Required when
                      config['regime_filter'] == 'VIX_THRESHOLD'.
    fee             : Exchange fee fraction per action. Default 0.001.
    slippage        : Slippage fraction per action. Default 0.0005.
    initial_capital : Starting account balance. Default 1.0 (normalised).

    Returns
    -------
    equity  : pd.Series  cumulative equity normalised to 1.0 at start
    returns : pd.Series  daily net returns after costs
    """
    df, buy, sell = _generate_signals(prices, config, vix)

    if df.empty or buy.sum() == 0:
        empty = pd.Series(dtype=float)
        return empty, empty

    df["signal"] = 0
    df.loc[buy, "signal"] = 1
    df.loc[sell, "signal"] = -1

    position = _build_positions(df["signal"])
    equity, returns = _dollar_simulation(
        closes=df["close"],
        position=position,
        initial_capital=initial_capital,
        fee=fee,
        slippage=slippage,
    )
    equity.name = "composite_equity"
    returns.name = "returns"
    return equity, returns


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _generate_signals(
    prices: pd.DataFrame,
    config: dict,
    vix: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Return (df, buy_mask, sell_mask) for the given config.

    *buy_mask* and *sell_mask* are boolean Series indexed like df.
    Entry conditions from the primary indicator are additionally gated by
    trend and regime filters (if configured).
    """
    df = prices.copy()
    close = df["close"]

    primary = config["primary_indicator"]

    # --- Primary indicator: raw buy / sell signals ---
    if primary == "RSI":
        buy, sell = _rsi_signals(
            close,
            config["rsi_period"],
            config["rsi_entry_level"],
            config["rsi_exit_level"],
        )
    elif primary == "MACD":
        buy, sell = _macd_signals(
            close,
            config["macd_fast"],
            config["macd_slow"],
            config["macd_signal"],
        )
    elif primary == "ROC":
        buy, sell = _roc_signals(
            close,
            config["roc_period"],
            config["roc_entry_threshold"],
        )
    elif primary == "BB_PCT":
        buy, sell = _bb_pct_signals(
            close,
            config["bb_period"],
            config["bb_std"],
            config["bb_entry_band"],
        )
    elif primary == "VWAP":
        buy, sell = _vwap_signals(df, config["vwap_period"])
    elif primary == "MFI":
        buy, sell = _mfi_signals(
            df,
            config["mfi_period"],
            config["mfi_entry_level"],
            config["mfi_exit_level"],
        )
    else:
        raise ValueError(f"Unknown primary indicator: {primary!r}")

    # --- Trend filter: gates BUY signals only ---
    trend_filter = config.get("trend_filter", "None")
    if trend_filter == "SMA":
        sma = tat.SMAIndicator(close=close, window=config["trend_period"]).sma_indicator()
        trend_ok = close > sma
        buy = buy & trend_ok.fillna(False)
    elif trend_filter == "EMA":
        ema = tat.EMAIndicator(close=close, window=config["trend_period"]).ema_indicator()
        trend_ok = close > ema
        buy = buy & trend_ok.fillna(False)

    # --- Regime filter: gates BUY signals only ---
    regime_filter = config.get("regime_filter", "None")
    if regime_filter == "VIX_THRESHOLD":
        if vix is None:
            raise ValueError("VIX DataFrame required for VIX_THRESHOLD regime filter")
        vix_close = vix["close"].reindex(df.index).ffill()
        regime_ok = vix_close < config["vix_threshold"]
        buy = buy & regime_ok.fillna(False)
    elif regime_filter == "ADX":
        if "high" in df.columns and "low" in df.columns:
            adx_ind = tat.ADXIndicator(
                high=df["high"],
                low=df["low"],
                close=close,
                window=config["adx_period"],
            )
            adx = adx_ind.adx()
        else:
            # Fall back to computing ADX from close only via ROC volatility proxy
            adx = close.rolling(config["adx_period"]).std() / close.rolling(config["adx_period"]).mean() * 100
        regime_ok = adx < config["adx_threshold"]
        buy = buy & regime_ok.fillna(False)

    # Drop NaN rows (warm-up period from indicator computations)
    valid = ~(buy.isna() | sell.isna())
    df = df[valid]
    buy = buy[valid]
    sell = sell[valid]

    return df, buy, sell


def _rsi_signals(
    close: pd.Series,
    period: int,
    entry_level: float,
    exit_level: float,
) -> tuple[pd.Series, pd.Series]:
    rsi = tam.RSIIndicator(close=close, window=period).rsi()
    rsi_prev = rsi.shift(1)
    buy = (rsi >= entry_level) & (rsi_prev < entry_level)
    sell = (rsi <= exit_level) & (rsi_prev > exit_level)
    return buy.fillna(False), sell.fillna(False)


def _macd_signals(
    close: pd.Series,
    fast: int,
    slow: int,
    signal_w: int,
) -> tuple[pd.Series, pd.Series]:
    macd_ind = tat.MACD(close=close, window_fast=fast, window_slow=slow, window_sign=signal_w)
    macd_line = macd_ind.macd()
    macd_sig = macd_ind.macd_signal()
    macd_prev = macd_line.shift(1)
    sig_prev = macd_sig.shift(1)
    buy = (macd_line > macd_sig) & (macd_prev <= sig_prev)
    sell = (macd_line < macd_sig) & (macd_prev >= sig_prev)
    return buy.fillna(False), sell.fillna(False)


def _roc_signals(
    close: pd.Series,
    period: int,
    entry_threshold: float,
) -> tuple[pd.Series, pd.Series]:
    roc = tam.ROCIndicator(close=close, window=period).roc()
    roc_prev = roc.shift(1)
    buy = (roc >= entry_threshold) & (roc_prev < entry_threshold)
    sell = (roc <= -entry_threshold) & (roc_prev > -entry_threshold)
    return buy.fillna(False), sell.fillna(False)


def _bb_pct_signals(
    close: pd.Series,
    period: int,
    n_std: float,
    entry_band: float,
) -> tuple[pd.Series, pd.Series]:
    bb = tav.BollingerBands(close=close, window=period, window_dev=n_std)
    pct_b = bb.bollinger_pband()
    pct_prev = pct_b.shift(1)
    exit_band = 1.0 - entry_band
    buy = (pct_b >= entry_band) & (pct_prev < entry_band)
    sell = (pct_b <= exit_band) & (pct_prev > exit_band)
    return buy.fillna(False), sell.fillna(False)


def _mfi_signals(
    df: pd.DataFrame,
    period: int,
    entry_level: float,
    exit_level: float,
) -> tuple[pd.Series, pd.Series]:
    """
    Money Flow Index crossover signals (ta.volume.MFIIndicator).

    Entry : MFI crosses UP through entry_level (volume-backed momentum turning bullish)
    Exit  : MFI crosses DOWN through exit_level
    """
    mfi = tavol.MFIIndicator(
        high=df["high"],
        low=df["low"],
        close=df["close"],
        volume=df["volume"],
        window=period,
    ).money_flow_index()

    mfi_prev = mfi.shift(1)
    buy = (mfi >= entry_level) & (mfi_prev < entry_level)
    sell = (mfi <= exit_level) & (mfi_prev > exit_level)
    return buy.fillna(False), sell.fillna(False)


def _vwap_signals(
    df: pd.DataFrame,
    period: int,
) -> tuple[pd.Series, pd.Series]:
    """
    Rolling VWAP crossover signals.

    Entry : close crosses above VWAP (price momentum turning bullish)
    Exit  : close crosses below VWAP

    Requires high, low, close, volume columns. Falls back to a simple
    volume-weighted rolling mean if volume is flat/zero.
    """
    vwap = tavol.VolumeWeightedAveragePrice(
        high=df["high"],
        low=df["low"],
        close=df["close"],
        volume=df["volume"],
        window=period,
    ).volume_weighted_average_price()

    close = df["close"]
    close_prev = close.shift(1)
    vwap_prev = vwap.shift(1)

    buy = (close > vwap) & (close_prev <= vwap_prev)
    sell = (close < vwap) & (close_prev >= vwap_prev)
    return buy.fillna(False), sell.fillna(False)


def _dollar_simulation(
    closes: pd.Series,
    position: pd.Series,
    initial_capital: float,
    fee: float,
    slippage: float,
) -> tuple[pd.Series, pd.Series]:
    """
    Explicit share-based dollar simulation.

    For each day:
      - Flat → Long  (entry):  deduct cost, buy max shares affordable.
      - Long → Flat  (exit):   sell all shares, deduct cost from proceeds.
      - Long → Long  (hold):   mark balance to market (shares × close).
      - Flat → Flat  (hold):   balance unchanged (sitting in cash).

    Balance can never go below zero — if it does, no further trades are placed.
    """
    cost_per_action = fee + slippage
    balance = float(initial_capital)
    shares = 0.0
    prev_pos = 0.0

    balances: list[float] = []
    closes_arr = closes.values
    pos_arr = position.values

    for i in range(len(closes_arr)):
        close = float(closes_arr[i])
        pos = float(pos_arr[i])
        pos_change = pos - prev_pos

        if pos_change > 0 and balance > 0:
            # Entering long: deduct entry cost, invest remaining balance in shares
            entry_cost = balance * cost_per_action
            balance -= entry_cost
            shares = balance / close

        elif pos_change < 0 and shares > 0:
            # Exiting long: sell all shares, deduct exit cost from proceeds
            proceeds = shares * close
            exit_cost = proceeds * cost_per_action
            balance = proceeds - exit_cost
            shares = 0.0

        elif pos > 0 and shares > 0:
            # Holding: mark balance to market
            balance = shares * close

        # else: flat in cash — balance unchanged

        balance = max(balance, 0.0)  # floor at zero
        balances.append(balance)
        prev_pos = pos

    balance_series = pd.Series(balances, index=closes.index, dtype=float)
    returns = balance_series.pct_change().fillna(0.0)
    equity = balance_series / initial_capital

    return equity, returns


def _build_positions(signal: pd.Series) -> pd.Series:
    """Convert sparse signal series to continuous position (same as RSISMAStrategy)."""
    pos = pd.Series(0.0, index=signal.index)
    in_position = False
    for i, val in enumerate(signal):
        if not in_position and val == 1:
            in_position = True
        elif in_position and val == -1:
            in_position = False
        pos.iloc[i] = 1.0 if in_position else 0.0
    return pos
