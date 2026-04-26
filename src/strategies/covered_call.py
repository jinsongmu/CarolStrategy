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
    initial_shares: int = 200,
    initial_cash: float = 10_000.0,
) -> tuple[pd.Series, pd.Series, pd.DataFrame, pd.Series]:
    """
    Run a covered call buy-write backtest.

    Parameters
    ----------
    prices         : Daily OHLCV DataFrame indexed by date. Must have 'close'.
    vix            : Daily ^VIX DataFrame indexed by date. Must have 'close'.
    delta_target   : Target call delta for the short leg (0.10–0.50). Default 0.30.
    dte            : Calendar days to expiration for each call. Default 30.
    fee            : Exchange fee fraction per option trade action. Default 0.001.
    slippage       : Slippage fraction per option trade action. Default 0.0005.
    iv_filter      : If True, only sell a call when VIX > its rolling iv_window-day mean.
                     Default False.
    iv_window      : Rolling window (days) for the VIX mean used in the IV filter. Default 10.
    initial_shares : Number of shares held at the start. Default 100.
    initial_cash   : Cash reserve at the start (dollars). Default $10,000.

    Premium handling
    ----------------
    One standard contract covers exactly 100 shares regardless of initial_shares.
    - At call open: premium (× 100) is received immediately into cash.
    - At expiry (expired): no cash change; premium is already banked.
    - At expiry (exercised): 100 shares are delivered at the strike price
      (cash += strike × 100; shares -= 100). The position is re-established only
      if cash is sufficient (cash -= close × 100 × (1 + cost_per_action);
      shares += 100). If cash is insufficient, the re-buy is skipped and the
      share count remains reduced.

    Returns
    -------
    cc_equity    : pd.Series  normalised total portfolio value (shares × price + cash), starts at 1.0
    bnh_equity   : pd.Series  buy-and-hold equity (prices / prices[0]), starts at 1.0
    trades_df    : pd.DataFrame  trade log with dollar P&L per cycle
    cash_series  : pd.Series  daily cash balance in dollars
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

    # Buy-and-hold equity: total assets (shares × price + idle cash), same basis as CC
    _initial_pv = initial_shares * prices["close"].iloc[0] + initial_cash
    bnh_equity = (initial_shares * prices["close"] + initial_cash) / _initial_pv
    bnh_equity.name = "bnh_equity"

    # Identify first trading day of each calendar month
    month_starts = _first_trading_day_of_each_month(prices.index)

    # -----------------------------------------------------------------------
    # Backtest loop — explicit cash + share tracking
    # -----------------------------------------------------------------------
    open_call: dict | None = None
    trades: list[dict] = []

    closes = prices["close"].values
    dates  = prices.index
    n      = len(dates)

    # Portfolio state
    cash   = initial_cash
    shares = initial_shares
    CONTRACT_SHARES = 100  # 1 standard option contract always covers 100 shares

    portfolio_values = np.zeros(n, dtype=float)
    cash_values      = np.zeros(n, dtype=float)

    def _close_call(close: float, strike: float, entry_close: float,
                    net_premium_per_share: float, pv_at_open: float,
                    is_eod: bool = False):
        """Settle an open call and return (outcome, cycle_pnl_usd, shares_delta, cash_delta)."""
        nonlocal cash, shares

        if close > strike:
            # Exercised: deliver 100 shares at strike price
            shares -= CONTRACT_SHARES
            cash   += strike * CONTRACT_SHARES          # receive strike proceeds

            # Re-buy only if cash is sufficient; otherwise position stays reduced
            rebuy_cost = close * CONTRACT_SHARES * (1.0 + cost_per_action)
            if cash >= rebuy_cost:
                cash   -= rebuy_cost
                shares += CONTRACT_SHARES
                outcome = "exercised (eod)" if is_eod else "exercised"
            else:
                outcome = "exercised – no rebuy (eod)" if is_eod else "exercised – no rebuy"
        else:
            # Expired: premium already in cash, shares unchanged
            outcome = "expired (eod)" if is_eod else "expired"

        pv_end        = shares * close + cash
        cycle_pnl_usd = pv_end - pv_at_open
        cycle_pnl_frac = cycle_pnl_usd / pv_at_open if pv_at_open else 0.0
        return outcome, cycle_pnl_usd, cycle_pnl_frac, net_premium_per_share * CONTRACT_SHARES

    for i, date in enumerate(dates):
        close = closes[i]
        sigma = sigma_series.iloc[i] if i < len(sigma_series) else np.nan

        # ----------------------------------------------------------------
        # Check expiry of the open call
        # ----------------------------------------------------------------
        if open_call is not None and date >= open_call["expiry_date"]:
            outcome, cycle_pnl_usd, cycle_pnl_frac, premium_usd = _close_call(
                close=close,
                strike=open_call["strike"],
                entry_close=open_call["entry_close"],
                net_premium_per_share=open_call["net_premium_per_share"],
                pv_at_open=open_call["pv_at_open"],
            )
            trades.append({
                "entry_date":        open_call["entry_date"],
                "expiry_date":       date,
                "underlying_entry":  round(open_call["entry_close"], 2),
                "strike":            round(open_call["strike"], 2),
                "premium_collected": round(open_call["net_premium_per_share"], 4),
                "premium_usd":       round(premium_usd, 2),
                "outcome":           outcome,
                "cycle_pnl_usd":     round(cycle_pnl_usd, 2),
                "cycle_pnl_frac":    round(cycle_pnl_frac, 6),
            })
            open_call = None

        # ----------------------------------------------------------------
        # Open a new call on the first trading day of the month
        # Must hold at least CONTRACT_SHARES to write a covered call
        # ----------------------------------------------------------------
        if date in month_starts and open_call is None and shares >= CONTRACT_SHARES:
            if pd.isna(sigma) or sigma <= 0:
                pass  # no VIX data; skip
            elif iv_filter and sigma <= vix_rolling_mean.iloc[i]:
                pass  # IV not elevated; hold naked
            else:
                T = dte / 365.0
                K = find_delta_strike(S=close, T=T, r=0.0, sigma=sigma,
                                      target_delta=delta_target)
                net_premium_per_share = call_price(S=close, K=K, T=T, r=0.0, sigma=sigma) \
                                        * (1.0 - cost_per_action)

                # Collect premium for exactly 1 contract (100 shares)
                cash += net_premium_per_share * CONTRACT_SHARES

                expiry_target = date + pd.Timedelta(days=dte)
                future        = dates[dates >= expiry_target]
                expiry_date   = future[0] if len(future) else dates[-1]

                open_call = {
                    "entry_date":            date,
                    "entry_idx":             i,
                    "expiry_date":           expiry_date,
                    "strike":                K,
                    "net_premium_per_share": net_premium_per_share,
                    "entry_close":           close,
                    "pv_at_open":            shares * close + cash,
                }

        portfolio_values[i] = shares * close + cash
        cash_values[i]      = cash

    # Close any call still open at end of data
    if open_call is not None:
        outcome, cycle_pnl_usd, cycle_pnl_frac, premium_usd = _close_call(
            close=closes[-1],
            strike=open_call["strike"],
            entry_close=open_call["entry_close"],
            net_premium_per_share=open_call["net_premium_per_share"],
            pv_at_open=open_call["pv_at_open"],
            is_eod=True,
        )
        portfolio_values[-1] = shares * closes[-1] + cash
        cash_values[-1]      = cash
        trades.append({
            "entry_date":        open_call["entry_date"],
            "expiry_date":       dates[-1],
            "underlying_entry":  round(open_call["entry_close"], 2),
            "strike":            round(open_call["strike"], 2),
            "premium_collected": round(open_call["net_premium_per_share"], 4),
            "premium_usd":       round(premium_usd, 2),
            "outcome":           outcome,
            "cycle_pnl_usd":     round(cycle_pnl_usd, 2),
            "cycle_pnl_frac":    round(cycle_pnl_frac, 6),
        })

    # -----------------------------------------------------------------------
    # Build output series
    # -----------------------------------------------------------------------
    initial_pv = initial_shares * closes[0] + initial_cash

    cc_equity = pd.Series(
        portfolio_values / initial_pv,
        index=dates,
        name="cc_equity",
    )

    cash_series = pd.Series(
        cash_values,
        index=dates,
        name="cash",
    )

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["entry_date", "expiry_date", "underlying_entry", "strike",
                 "premium_collected", "premium_usd", "outcome",
                 "cycle_pnl_usd", "cycle_pnl_frac"]
    )

    return cc_equity, bnh_equity, trades_df, cash_series


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _first_trading_day_of_each_month(index: pd.DatetimeIndex) -> set:
    """Return the set of dates that are the first trading day of their month."""
    df = pd.DataFrame({"date": index})
    df["ym"] = df["date"].dt.to_period("M")
    first = df.groupby("ym")["date"].min()
    return set(first.values)
