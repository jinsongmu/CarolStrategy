"""
Walk-Forward Engine for the Iron Condor Simulator
===================================================

Same rolling-window structure as VIXRegimeEngine:
  - 12-month in-sample: grid-search params → maximise Sharpe
  -  3-month out-of-sample: apply best params blindly → collect returns

Default search space (36 combinations)
---------------------------------------
  call_delta_target : [0.15, 0.20, 0.25]
  put_delta_target  : [0.15, 0.20, 0.25]
  profit_target     : [0.25, 0.50]
  loss_limit        : [1.5, 2.0]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import numpy as np
import pandas as pd

from ..strategies.iron_condor import run_iron_condor_backtest
from ..results.metrics import compute_metrics

# ---------------------------------------------------------------------------
# Default parameter grid
# ---------------------------------------------------------------------------
DEFAULT_IC_PARAM_GRID: list[dict] = [
    {
        "call_delta_target": cd,
        "put_delta_target": pd_,
        "profit_target": pt,
        "loss_limit": ll,
    }
    for cd, pd_, pt, ll in product(
        [0.15, 0.20, 0.25],
        [0.15, 0.20, 0.25],
        [0.25, 0.50],
        [1.5, 2.0],
    )
]


@dataclass
class ICFoldResult:
    fold_num: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    best_params: dict
    is_sharpe: float
    oos_equity: pd.Series
    oos_returns: pd.Series
    oos_metrics: dict = field(default_factory=dict)


class IronCondorEngine:
    """
    Walk-forward optimisation for the Iron Condor Simulator.

    Parameters
    ----------
    train_months : int   In-sample window length. Default 12.
    test_months  : int   OOS window length. Default 3.
    fee          : float Fee fraction per option leg action. Default 0.001.
    slippage     : float Slippage fraction per unit. Default 0.0005.
    wing_width   : float Strike distance (points) from short to long legs. Default 50.
    dte          : int   Calendar days to expiration per cycle. Default 30.
    param_grid   : list[dict] or None  IC parameter combos to search.
    """

    def __init__(
        self,
        train_months: int = 12,
        test_months: int = 3,
        fee: float = 0.0010,
        slippage: float = 0.0005,
        wing_width: float = 50.0,
        dte: int = 30,
        param_grid: list[dict] | None = None,
    ) -> None:
        self.train_months = train_months
        self.test_months = test_months
        self.fee = fee
        self.slippage = slippage
        self.wing_width = wing_width
        self.dte = dte
        self.param_grid = param_grid or DEFAULT_IC_PARAM_GRID

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        prices: pd.DataFrame,
        vix: pd.DataFrame,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[list[ICFoldResult], pd.Series, pd.Series]:
        """
        Execute walk-forward analysis.

        Returns
        -------
        folds        : list[ICFoldResult]
        oos_equity   : pd.Series  stitched OOS equity (starts at 1.0)
        naive_equity : pd.Series  full-period run with default params
        """
        fold_configs = self._generate_folds(prices.index)
        if not fold_configs:
            raise ValueError(
                f"Not enough data for any fold. "
                f"Need ≥ {self.train_months + self.test_months} months."
            )

        folds: list[ICFoldResult] = []
        oos_returns_list: list[pd.Series] = []

        for i, (train_start, train_end, test_start, test_end) in enumerate(fold_configs):
            train_p = prices.loc[train_start:train_end]
            train_v = vix.loc[train_start:train_end]
            test_p = prices.loc[test_start:test_end]
            test_v = vix.loc[test_start:test_end]

            best_params, is_sharpe = self._optimise(train_p, train_v)
            oos_equity, _, _ = run_iron_condor_backtest(
                test_p, test_v,
                fee=self.fee, slippage=self.slippage,
                wing_width=self.wing_width, dte=self.dte,
                **best_params,
            )
            oos_returns = oos_equity.pct_change().fillna(0.0)
            oos_returns.name = "returns"
            oos_metrics = compute_metrics(oos_returns, oos_equity)

            folds.append(ICFoldResult(
                fold_num=i + 1,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                best_params=best_params,
                is_sharpe=is_sharpe,
                oos_equity=oos_equity,
                oos_returns=oos_returns,
                oos_metrics=oos_metrics,
            ))
            oos_returns_list.append(oos_returns)

            if progress_callback:
                progress_callback(i + 1, len(fold_configs))

        oos_equity = _stitch_equity(oos_returns_list)

        # Naïve baseline: default params on full period (no walk-forward)
        naive_equity, _, _ = run_iron_condor_backtest(
            prices, vix, fee=self.fee, slippage=self.slippage,
            wing_width=self.wing_width, dte=self.dte,
        )

        return folds, oos_equity, naive_equity

    def get_fold_count(self, prices: pd.DataFrame) -> int:
        return len(self._generate_folds(prices.index))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_folds(
        self, index: pd.DatetimeIndex
    ) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        start, end = index.min(), index.max()
        folds = []
        fold_start = start
        while True:
            train_end = fold_start + pd.DateOffset(months=self.train_months)
            test_end = train_end + pd.DateOffset(months=self.test_months)
            if test_end > end:
                break
            folds.append((
                _snap_before(index, fold_start),
                _snap_before(index, train_end),
                _snap_after(index, train_end),
                _snap_before(index, test_end),
            ))
            fold_start += pd.DateOffset(months=self.test_months)
        return folds

    def _optimise(
        self, train_p: pd.DataFrame, train_v: pd.DataFrame
    ) -> tuple[dict, float]:
        best_sharpe = -np.inf
        best_params = self.param_grid[0]
        for params in self.param_grid:
            try:
                eq, _, _ = run_iron_condor_backtest(
                    train_p, train_v,
                    fee=self.fee, slippage=self.slippage,
                    wing_width=self.wing_width, dte=self.dte,
                    **params,
                )
            except ValueError:
                continue
            returns = eq.pct_change().fillna(0.0)
            if returns.empty or returns.std() == 0:
                continue
            sharpe = _sharpe(returns)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = params
        return best_params, float(best_sharpe)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stitch_equity(returns_list: list[pd.Series]) -> pd.Series:
    if not returns_list:
        return pd.Series(dtype=float)
    combined = pd.concat(returns_list).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]
    equity = (1.0 + combined).cumprod()
    equity.name = "oos_equity"
    return equity


def _sharpe(returns: pd.Series, periods: int = 252) -> float:
    std = returns.std()
    return float(returns.mean() / std * np.sqrt(periods)) if std > 0 else 0.0


def _snap_before(index: pd.DatetimeIndex, dt: pd.Timestamp) -> pd.Timestamp:
    subset = index[index <= dt]
    return subset[-1] if len(subset) else index[0]


def _snap_after(index: pd.DatetimeIndex, dt: pd.Timestamp) -> pd.Timestamp:
    subset = index[index >= dt]
    return subset[0] if len(subset) else index[-1]
