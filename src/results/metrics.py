"""
Performance metrics for strategy returns and equity curves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(returns: pd.Series, equity: pd.Series) -> dict:
    """
    Compute standard strategy performance metrics.

    Parameters
    ----------
    returns : pd.Series  Daily net returns (after costs).
    equity  : pd.Series  Cumulative equity starting at 1.0.

    Returns
    -------
    dict with keys:
        total_return, cagr, sharpe, max_drawdown,
        win_rate, profit_factor, num_trades
    """
    if returns.empty or equity.empty:
        return _empty_metrics()

    n_days = len(returns)
    n_years = max(n_days / 252, 1e-6)

    total_return = float(equity.iloc[-1] - 1.0)
    cagr = float(equity.iloc[-1] ** (1.0 / n_years) - 1.0)
    sharpe = _sharpe(returns)
    max_dd = _max_drawdown(equity)

    active = returns[returns != 0]
    winning = active[active > 0]
    losing = active[active < 0]
    num_trades = int(len(active))
    win_rate = float(len(winning) / num_trades) if num_trades else 0.0
    gross_loss = abs(losing.sum())
    profit_factor = (
        float(winning.sum() / gross_loss) if gross_loss > 0 else float("inf")
    )

    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "num_trades": num_trades,
    }


def _sharpe(returns: pd.Series, periods: int = 252) -> float:
    std = returns.std()
    return float(returns.mean() / std * np.sqrt(periods)) if std > 0 else 0.0


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(dd.min())


def _empty_metrics() -> dict:
    return {
        "total_return": 0.0,
        "cagr": 0.0,
        "sharpe": 0.0,
        "max_drawdown": 0.0,
        "win_rate": 0.0,
        "profit_factor": 0.0,
        "num_trades": 0,
    }
