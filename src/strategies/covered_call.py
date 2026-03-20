"""
Covered Call (Buy-Write) Strategy
===================================

Simulates a synthetic covered call position on any ticker:
  - Hold 1 unit of the underlying continuously.
  - On the first trading day of each month, sell a call option at `delta_target`
    with approximately `dte` calendar days to expiration.
  - Option premium is estimated via Black-Scholes using ^VIX / 100 as IV.
  - At expiry:
      - close > strike  → exercised: gain capped at (strike - entry + premium)
      - close ≤ strike  → expired worthless: keep full premium, underlying unchanged

IV Filter (optional)
---------------------
  When iv_filter=True, a call is only sold if IV (VIX) on the entry day is
  above its rolling iv_window-day mean — i.e., IV is picking up relative to
  recent history. Months where IV is below the rolling mean are skipped:
  the underlying is held naked with no call written. This concentrates
  premium collection in higher-IV environments where premiums are richer.

Cost model (same as RSISMAStrategy)
-------------------------------------
  Exchange fee : 0.10% per option-leg trade action
  Slippage     : 0.05% per option-leg trade action
  Applied on option open AND (if exercised) on the underlying re-purchase.

Returns
-------
cc_equity   : pd.Series  cumulative equity of the covered call position (starts at 1.0)
bnh_equity  : pd.Series  cumulative buy-and-hold equity (prices / prices[0])
trades_df   : pd.DataFrame  one row per completed option cycle
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import numpy as np

from ..utils.black_scholes import call_price, find_delta_strike


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_covered_call_backtest(
    prices: pd.DataFrame,
    vix: pd.DataFrame,
    delta_target: float = 0.30,
    dte: int = 30,
    fee: float = 0.0010,
    slippage: float = 0.0005,
    iv_filter: bool = False,
    iv_window: int = 10,
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """
    Run a covered call buy-write backtest.

    Parameters
    ----------
    prices       : Daily OHLCV DataFrame indexed by date. Must have 'close'.
    vix          : Daily ^VIX DataFrame indexed by date. Must have 'close'.
    delta_target : Target call delta for the short leg (0.10–0.50). Default 0.30.
    dte          : Calendar days to expiration for each call. Default 30.
    fee          : Exchange fee fraction per option trade action. Default 0.001.
    slippage     : Slippage fraction per option trade action. Default 0.0005.
    iv_filter    : If True, only sell a call when VIX > its rolling iv_window-day mean
                   (IV is picking up). Skipped months hold the underlying naked. Default False.
    iv_window    : Rolling window (trading days) for the VIX mean used in the IV filter.
                   Default 10.

    Returns
    -------
    cc_equity  : pd.Series  indexed by date, starts at 1.0
    bnh_equity : pd.Series  indexed by date, starts at 1.0
    trades_df  : pd.DataFrame  trade log
    """
    if len(prices) < dte + 5:
        raise ValueError(
            f"Need at least {dte + 5} trading days of data; "
            f"got {len(prices)}. Widen your date range."
        )

    # Align VIX to the same index, forward-fill gaps
    sigma_series = (
        vix["close"]
        .reindex(prices.index)
        .ffill()
        .div(100.0)          # VIX is in percentage points; convert to decimal
    )

    # IV filter: rolling mean of VIX used to judge whether IV is "picking up"
    vix_rolling_mean = (
        sigma_series.rolling(window=iv_window, min_periods=1).mean()
    )

    cost_per_action = fee + slippage

    # Buy-and-hold equity: just normalise close to start at 1.0
    bnh_equity = prices["close"] / prices["close"].iloc[0]
    bnh_equity.name = "bnh_equity"

    # Identify first trading day of each calendar month
    month_starts = _first_trading_day_of_each_month(prices.index)

    # -----------------------------------------------------------------------
    # Backtest loop
    # -----------------------------------------------------------------------
    open_call: dict | None = None
    trades: list[dict] = []

    # daily_multipliers[i] = factor to apply to rolling equity on day i
    # Default = underlying daily return (investor holds shares continuously)
    closes = prices["close"].values
    dates = prices.index
    n = len(dates)

    # We track equity as a running product of daily multipliers
    daily_mult = np.ones(n, dtype=float)

    # Underlying daily return (from close to close)
    # day 0: no prior day → 0% return
    underlying_returns = np.zeros(n, dtype=float)
    underlying_returns[1:] = closes[1:] / closes[:-1] - 1.0

    for i, date in enumerate(dates):
        close = closes[i]
        sigma = sigma_series.iloc[i] if i < len(sigma_series) else np.nan

        # ----------------------------------------------------------------
        # Check expiry of the open call
        # ----------------------------------------------------------------
        if open_call is not None and date >= open_call["expiry_date"]:
            strike = open_call["strike"]
            premium = open_call["net_premium"]          # already net of open cost
            entry_close = open_call["entry_close"]
            entry_idx = open_call["entry_idx"]

            if close > strike:
                # Exercised: underlying shares called away at strike price.
                # Investor receives strike (not the higher market close).
                # Re-purchases underlying at close on the same day.
                # Net P&L vs uncapped: -(close - strike) + premium (premium offsets partial loss)
                cap_gain = (strike - entry_close) / entry_close      # capped underlying gain
                premium_contribution = premium / entry_close          # premium as fraction of capital
                exercise_cost = cost_per_action                       # cost of underlying re-purchase
                cycle_excess_return = cap_gain + premium_contribution - exercise_cost
                outcome = "exercised"
            else:
                # Expired: keep full premium; underlying held at market price
                # (underlying return already captured in daily_mult via underlying_returns)
                cap_gain = None
                premium_contribution = premium / entry_close
                exercise_cost = 0.0
                cycle_excess_return = premium_contribution
                outcome = "expired"

            # Inject the premium/cap adjustment into the entry day's multiplier
            # We record it as a one-time adjustment on the expiry day
            # to avoid re-weighting every day of the cycle
            daily_mult[i] += cycle_excess_return

            trades.append({
                "entry_date": open_call["entry_date"],
                "expiry_date": date,
                "underlying_entry": round(entry_close, 2),
                "strike": round(strike, 2),
                "premium_collected": round(open_call["net_premium"], 4),
                "outcome": outcome,
                "cycle_pnl_frac": round(cycle_excess_return, 6),
            })
            open_call = None

        # ----------------------------------------------------------------
        # Open a new call on the first trading day of the month
        # ----------------------------------------------------------------
        if date in month_starts and open_call is None:
            if pd.isna(sigma) or sigma <= 0:
                continue                    # no VIX data; skip this month

            # IV filter: only sell when VIX is above its rolling mean (IV picking up)
            if iv_filter and sigma <= vix_rolling_mean.iloc[i]:
                continue                    # IV not elevated; hold underlying naked

            T = dte / 365.0
            K = find_delta_strike(S=close, T=T, r=0.0, sigma=sigma, target_delta=delta_target)
            premium_raw = call_price(S=close, K=K, T=T, r=0.0, sigma=sigma)

            # Deduct open cost from premium actually received
            net_premium = premium_raw * (1.0 - cost_per_action)

            # Expiry = first trading day on or after date + dte calendar days
            expiry_target = date + pd.Timedelta(days=dte)
            future = dates[dates >= expiry_target]
            expiry_date = future[0] if len(future) else dates[-1]

            open_call = {
                "entry_date": date,
                "entry_idx": i,
                "expiry_date": expiry_date,
                "strike": K,
                "net_premium": net_premium,
                "entry_close": close,
            }

    # Close any call still open at end of data (treat as expired at last close)
    if open_call is not None:
        close = closes[-1]
        strike = open_call["strike"]
        premium = open_call["net_premium"]
        entry_close = open_call["entry_close"]
        if close > strike:
            cap_gain = (strike - entry_close) / entry_close
            outcome = "exercised (eod)"
            cycle_excess_return = cap_gain + premium / entry_close - cost_per_action
        else:
            outcome = "expired (eod)"
            cycle_excess_return = premium / entry_close
        daily_mult[-1] += cycle_excess_return
        trades.append({
            "entry_date": open_call["entry_date"],
            "expiry_date": dates[-1],
            "underlying_entry": round(entry_close, 2),
            "strike": round(strike, 2),
            "premium_collected": round(premium, 4),
            "outcome": outcome,
            "cycle_pnl_frac": round(cycle_excess_return, 6),
        })

    # -----------------------------------------------------------------------
    # Build equity series
    # -----------------------------------------------------------------------
    # cc investor earns underlying returns every day PLUS the option cycle adjustments
    cc_daily = underlying_returns + daily_mult - 1.0   # combined daily factor
    cc_daily[0] = 0.0                                   # day 0: no return

    cc_equity = pd.Series(
        (1.0 + cc_daily).cumprod(),
        index=dates,
        name="cc_equity",
    )

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["entry_date", "expiry_date", "underlying_entry",
                 "strike", "premium_collected", "outcome", "cycle_pnl_frac"]
    )

    return cc_equity, bnh_equity, trades_df


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _first_trading_day_of_each_month(index: pd.DatetimeIndex) -> set:
    """Return the set of dates that are the first trading day of their month."""
    df = pd.DataFrame({"date": index})
    df["ym"] = df["date"].dt.to_period("M")
    first = df.groupby("ym")["date"].min()
    return set(first.values)
