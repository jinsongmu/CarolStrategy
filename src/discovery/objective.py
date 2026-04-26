"""
Optuna objective functions for strategy discovery.

Each objective function performs a single train/test split backtest,
optimising *in-sample* parameters and reporting *out-of-sample* metrics.
This is a lightweight alternative to full walk-forward optimisation — it
runs fast enough to evaluate hundreds of trials in minutes.

Use the walk-forward engines (in src/backtest/) on the winning strategies
to get robust out-of-sample validation.
"""

from __future__ import annotations

import warnings
from typing import Callable

import optuna
import pandas as pd

from src.results.metrics import compute_metrics
from src.strategies.composite_strategy import run_composite_backtest
from src.strategies.vix_regime import run_vix_regime_backtest
from src.strategies.skew_contrarian import run_skew_contrarian_backtest
from src.discovery.search_space import (
    suggest_equity_config,
    suggest_vix_config,
    suggest_skew_config,
)

# Suppress ta library FutureWarnings during search
warnings.filterwarnings("ignore", category=FutureWarning)

_METRIC_KEYS = {"sharpe", "cagr", "total_return", "max_drawdown"}


def make_objective(
    strategy_type: str,
    prices: pd.DataFrame,
    vix: pd.DataFrame | None = None,
    skew: pd.DataFrame | None = None,
    train_ratio: float = 0.7,
    target_metric: str = "sharpe",
    fee: float = 0.0010,
    slippage: float = 0.0005,
    allowed_indicators: list[str] | None = None,
) -> Callable[[optuna.Trial], float]:
    """
    Build an Optuna objective function for the given strategy type.

    Parameters
    ----------
    strategy_type : "equity", "vix", or "skew"
    prices        : Full daily OHLCV DataFrame.
    vix           : VIX daily DataFrame (required for "vix" and optionally for equity+VIX filter).
    skew          : SKEW daily DataFrame (required for "skew").
    train_ratio   : Fraction of data used for training (in-sample optimisation). Default 0.7.
    target_metric : Metric to maximise during in-sample search. One of:
                    "sharpe", "cagr", "total_return". Default "sharpe".
    fee           : Exchange fee per action. Default 0.001.
    slippage      : Slippage per action. Default 0.0005.
    allowed_indicators : For equity strategy, which primary indicators to include.

    Returns
    -------
    Callable[[optuna.Trial], float]
        Optuna objective that returns the *OOS* value of target_metric.
    """
    if target_metric not in _METRIC_KEYS:
        raise ValueError(f"target_metric must be one of {_METRIC_KEYS}")

    split_idx = int(len(prices) * train_ratio)
    train_prices = prices.iloc[:split_idx]
    test_prices = prices.iloc[split_idx:]

    if vix is not None:
        train_vix = vix.loc[vix.index.isin(train_prices.index) | (vix.index <= train_prices.index[-1])]
        test_vix = vix.loc[vix.index.isin(test_prices.index) | (vix.index <= test_prices.index[-1])]
    else:
        train_vix = test_vix = None

    if skew is not None:
        train_skew = skew.loc[skew.index.isin(train_prices.index) | (skew.index <= train_prices.index[-1])]
        test_skew = skew.loc[skew.index.isin(test_prices.index) | (skew.index <= test_prices.index[-1])]
    else:
        train_skew = test_skew = None

    def _score(equity: pd.Series, returns: pd.Series, metric: str) -> float:
        if equity.empty or returns.empty:
            return -999.0
        m = compute_metrics(returns, equity)
        val = m.get(metric, 0.0)
        # For max_drawdown we want to minimise — flip sign so Optuna maximises
        if metric == "max_drawdown":
            val = -val
        if not isinstance(val, float) or val != val:  # NaN check
            return -999.0
        return val

    def objective(trial: optuna.Trial) -> float:
        try:
            if strategy_type == "equity":
                config = suggest_equity_config(trial, allowed_indicators)
                # Validate equity requires vix when VIX_THRESHOLD filter selected
                if config.get("regime_filter") == "VIX_THRESHOLD" and vix is None:
                    raise optuna.TrialPruned()

                # In-sample run
                train_eq, train_ret = run_composite_backtest(
                    train_prices, config, vix=train_vix, fee=fee, slippage=slippage
                )
                is_score = _score(train_eq, train_ret, target_metric)

                # Out-of-sample run (same config, different slice)
                test_eq, test_ret = run_composite_backtest(
                    test_prices, config, vix=test_vix, fee=fee, slippage=slippage
                )
                oos_score = _score(test_eq, test_ret, target_metric)

            elif strategy_type == "vix":
                if vix is None:
                    raise ValueError("VIX DataFrame required for vix strategy type")
                config = suggest_vix_config(trial)
                train_eq, train_ret = run_vix_regime_backtest(
                    train_prices, train_vix, fee=fee, slippage=slippage, **config
                )
                is_score = _score(train_eq, train_ret, target_metric)
                test_eq, test_ret = run_vix_regime_backtest(
                    test_prices, test_vix, fee=fee, slippage=slippage, **config
                )
                oos_score = _score(test_eq, test_ret, target_metric)

            elif strategy_type == "skew":
                if skew is None:
                    raise ValueError("SKEW DataFrame required for skew strategy type")
                config = suggest_skew_config(trial)
                train_eq, train_ret = run_skew_contrarian_backtest(
                    train_prices, train_skew, fee=fee, slippage=slippage, **config
                )
                is_score = _score(train_eq, train_ret, target_metric)
                test_eq, test_ret = run_skew_contrarian_backtest(
                    test_prices, test_skew, fee=fee, slippage=slippage, **config
                )
                oos_score = _score(test_eq, test_ret, target_metric)

            else:
                raise ValueError(f"Unknown strategy_type: {strategy_type!r}")

            # Store extra attributes for the leaderboard
            trial.set_user_attr("is_score", is_score)
            trial.set_user_attr("oos_score", oos_score)

            if not test_eq.empty and not test_ret.empty:
                oos_m = compute_metrics(test_ret, test_eq)
                for k, v in oos_m.items():
                    trial.set_user_attr(f"oos_{k}", float(v) if v != float("inf") else 1e9)

            # Return the OOS metric — this is what Optuna maximises
            return oos_score

        except (optuna.TrialPruned, ValueError, KeyError):
            raise
        except Exception:
            return -999.0

    return objective
