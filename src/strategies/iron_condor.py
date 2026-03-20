"""
Synthetic Iron Condor Simulator
=================================

Simulates a monthly iron condor position on any ticker:
  - On the first trading day of each month, enter an iron condor:
      Short OTM call at call_delta_target (e.g. 0.20)
      Long OTM call  at call_delta_target - wing_width delta steps
      Short OTM put  at put_delta_target  (e.g. 0.20, OTM)
      Long OTM put   at put_delta_target  - wing_width delta steps
  - All legs priced via Black-Scholes using ^VIX / 100 as IV proxy
  - Hold until expiry OR close early:
      50% of max profit reached  → take profit
      Position loss >= 2x credit → stop loss

Cost model
----------
  Exchange fee : 0.10% per option-leg trade action (4 legs to open, 4 to close)
  Slippage     : 0.05% per option-leg trade action
  Applied on both open AND close of each leg.

Returns
-------
ic_equity   : pd.Series  cumulative equity of the iron condor strategy (starts at 1.0)
bnh_equity  : pd.Series  buy-and-hold equity (prices / prices[0])
trades_df   : pd.DataFrame  one row per completed iron condor cycle
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.black_scholes import call_price, put_price, find_delta_strike


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_iron_condor_backtest(
    prices: pd.DataFrame,
    vix: pd.DataFrame,
    call_delta_target: float = 0.20,
    put_delta_target: float = 0.20,
    wing_width: float = 50.0,
    profit_target: float = 0.50,   # close at 50% of max profit
    loss_limit: float = 2.0,       # close when loss = 2x credit received
    dte: int = 30,
    fee: float = 0.0010,
    slippage: float = 0.0005,
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """
    Run an iron condor backtest.

    Parameters
    ----------
    prices           : Daily OHLCV DataFrame indexed by date. Must have 'close'.
    vix              : Daily ^VIX DataFrame indexed by date. Must have 'close'.
    call_delta_target: Target call delta for the short call leg. Default 0.20.
    put_delta_target : Target put delta for the short put leg (absolute). Default 0.20.
    wing_width       : Strike distance (points) from short to long legs. Default 50.
    profit_target    : Fraction of max credit to take as profit. Default 0.50.
    loss_limit       : Multiple of max credit at which to stop out. Default 2.0.
    dte              : Calendar days to expiration per cycle. Default 30.
    fee              : Exchange fee fraction per option leg action. Default 0.001.
    slippage         : Slippage fraction per option leg action. Default 0.0005.

    Returns
    -------
    ic_equity  : pd.Series  indexed by date, starts at 1.0
    bnh_equity : pd.Series  indexed by date, starts at 1.0
    trades_df  : pd.DataFrame  trade log
    """
    if len(prices) < dte + 5:
        raise ValueError(
            f"Need at least {dte + 5} trading days of data; "
            f"got {len(prices)}. Widen your date range."
        )

    sigma_series = (
        vix["close"]
        .reindex(prices.index)
        .ffill()
        .div(100.0)
    )

    cost_per_leg = fee + slippage          # cost per 1 leg open or close action
    n_legs = 4                              # iron condor has 4 legs

    bnh_equity = prices["close"] / prices["close"].iloc[0]
    bnh_equity.name = "bnh_equity"

    month_starts = _first_trading_day_of_each_month(prices.index)

    closes = prices["close"].values
    dates = prices.index
    n = len(dates)

    # daily_pnl_frac[i] = fractional P&L contribution on day i (relative to capital = underlying price)
    daily_pnl_frac = np.zeros(n, dtype=float)

    open_ic: dict | None = None
    trades: list[dict] = []

    for i, date in enumerate(dates):
        close = closes[i]
        sigma = sigma_series.iloc[i] if i < len(sigma_series) else np.nan

        # ----------------------------------------------------------------
        # Check for exit of open iron condor
        # ----------------------------------------------------------------
        if open_ic is not None:
            T_remain = max((open_ic["expiry_date"] - date).days / 365.0, 0.0)
            current_ic_value = _ic_value(close, sigma, T_remain, open_ic)
            current_pnl = open_ic["initial_credit"] - current_ic_value

            should_close = False
            exit_reason = "expiry"

            if date >= open_ic["expiry_date"]:
                should_close = True
                exit_reason = "expiry"
            elif current_pnl >= profit_target * open_ic["initial_credit"]:
                should_close = True
                exit_reason = "profit_target"
            elif current_ic_value >= loss_limit * open_ic["initial_credit"]:
                should_close = True
                exit_reason = "loss_limit"

            if should_close:
                # Close cost: pay cost_per_leg × n_legs to close all positions
                close_cost = cost_per_leg * n_legs
                # Net P&L = credit received at open - current IC value - close cost
                net_pnl = current_pnl - close_cost
                # Normalise as fraction of underlying price at entry
                cycle_return = net_pnl / open_ic["entry_close"]
                daily_pnl_frac[i] += cycle_return

                trades.append({
                    "entry_date": open_ic["entry_date"],
                    "exit_date": date,
                    "entry_close": round(open_ic["entry_close"], 2),
                    "short_call_strike": round(open_ic["short_call_K"], 2),
                    "short_put_strike": round(open_ic["short_put_K"], 2),
                    "long_call_strike": round(open_ic["long_call_K"], 2),
                    "long_put_strike": round(open_ic["long_put_K"], 2),
                    "credit_received": round(open_ic["initial_credit"], 4),
                    "exit_reason": exit_reason,
                    "net_pnl_frac": round(cycle_return, 6),
                })
                open_ic = None

        # ----------------------------------------------------------------
        # Open a new iron condor on first trading day of month
        # ----------------------------------------------------------------
        if date in month_starts and open_ic is None:
            if pd.isna(sigma) or sigma <= 0:
                continue

            T = dte / 365.0

            # Short call: OTM call at call_delta_target
            short_call_K = find_delta_strike(S=close, T=T, r=0.0, sigma=sigma,
                                             target_delta=call_delta_target)
            # Long call wing: further OTM (higher strike)
            long_call_K = short_call_K + wing_width

            # Short put: OTM put at put_delta_target (abs delta)
            # put delta = -(1 - call_delta_equivalent) → use 1 - put_delta_target for call equiv
            short_put_K = find_delta_strike(S=close, T=T, r=0.0, sigma=sigma,
                                            target_delta=1.0 - put_delta_target)
            # Long put wing: further OTM (lower strike)
            long_put_K = short_put_K - wing_width

            # Price all 4 legs
            sc_price = call_price(close, short_call_K, T, 0.0, sigma)
            lc_price = call_price(close, long_call_K, T, 0.0, sigma)
            sp_price = put_price(close, short_put_K, T, 0.0, sigma)
            lp_price = put_price(close, long_put_K, T, 0.0, sigma)

            # Net credit = (short call + short put) - (long call + long put)
            gross_credit = (sc_price + sp_price) - (lc_price + lp_price)

            # Deduct open cost: cost_per_leg × n_legs legs
            open_cost = cost_per_leg * n_legs
            net_credit = gross_credit * (1.0 - cost_per_leg) - open_cost

            if net_credit <= 0:
                continue  # degenerate case; skip

            # Expiry: first trading day on or after date + dte calendar days
            expiry_target = date + pd.Timedelta(days=dte)
            future = dates[dates >= expiry_target]
            expiry_date = future[0] if len(future) else dates[-1]

            open_ic = {
                "entry_date": date,
                "entry_idx": i,
                "expiry_date": expiry_date,
                "entry_close": close,
                "short_call_K": short_call_K,
                "long_call_K": long_call_K,
                "short_put_K": short_put_K,
                "long_put_K": long_put_K,
                "entry_sigma": sigma,
                "initial_credit": net_credit,
            }

    # Close any IC still open at end of data
    if open_ic is not None:
        T_remain = 0.0
        close = closes[-1]
        sigma = sigma_series.iloc[-1]
        current_ic_value = _ic_value(close, sigma, T_remain, open_ic)
        current_pnl = open_ic["initial_credit"] - current_ic_value
        close_cost = cost_per_leg * n_legs
        net_pnl = current_pnl - close_cost
        cycle_return = net_pnl / open_ic["entry_close"]
        daily_pnl_frac[-1] += cycle_return
        trades.append({
            "entry_date": open_ic["entry_date"],
            "exit_date": dates[-1],
            "entry_close": round(open_ic["entry_close"], 2),
            "short_call_strike": round(open_ic["short_call_K"], 2),
            "short_put_strike": round(open_ic["short_put_K"], 2),
            "long_call_strike": round(open_ic["long_call_K"], 2),
            "long_put_strike": round(open_ic["long_put_K"], 2),
            "credit_received": round(open_ic["initial_credit"], 4),
            "exit_reason": "expiry (eod)",
            "net_pnl_frac": round(cycle_return, 6),
        })

    # Build equity series: IC investor earns daily_pnl_frac on top of no underlying exposure
    # (Iron condor is a premium-selling strategy; we treat capital as constant = initial underlying price)
    ic_equity = pd.Series(
        (1.0 + daily_pnl_frac).cumprod(),
        index=dates,
        name="ic_equity",
    )

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["entry_date", "exit_date", "entry_close",
                 "short_call_strike", "short_put_strike",
                 "long_call_strike", "long_put_strike",
                 "credit_received", "exit_reason", "net_pnl_frac"]
    )

    return ic_equity, bnh_equity, trades_df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ic_value(
    S: float, sigma: float, T: float, ic: dict
) -> float:
    """
    Mark-to-market value of the iron condor position at remaining time T.
    IC value = (short call - long call) + (short put - long put)
    We sold these, so current IC value = what it costs us to buy back.
    """
    sc = call_price(S, ic["short_call_K"], T, 0.0, sigma)
    lc = call_price(S, ic["long_call_K"], T, 0.0, sigma)
    sp = put_price(S, ic["short_put_K"], T, 0.0, sigma)
    lp = put_price(S, ic["long_put_K"], T, 0.0, sigma)
    return (sc - lc) + (sp - lp)


def _first_trading_day_of_each_month(index: pd.DatetimeIndex) -> set:
    """Return the set of dates that are the first trading day of their month."""
    df = pd.DataFrame({"date": index})
    df["ym"] = df["date"].dt.to_period("M")
    first = df.groupby("ym")["date"].min()
    return set(first.values)
