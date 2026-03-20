"""
Walk-Forward Engine for the SKEW Contrarian Strategy
======================================================

Same rolling-window structure as the other engines:
  - 12-month in-sample: grid-search params → maximise Sharpe
  -  3-month out-of-sample: apply best params blindly → collect returns

Default search space (36 combinations)
---------------------------------------
  skew_window : [30, 60, 90, 120]   rolling Z-score window (days)
  z_entry     : [1.0, 1.5, 2.0]     Z-score threshold to go long
  z_exit      : [-0.5, 0.0, 0.5]    Z-score threshold to go flat
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import numpy as np
import pandas as pd

from ..strategies.skew_contrarian import run_skew_contrarian_backtest
from ..results.metrics import compute_metrics

# ---------------------------------------------------------------------------
# Default parameter grid
# ---------------------------------------------------------------------------
DEFAULT_SKEW_PARAM_GRID: list[dict] = [
    {"skew_window": w, "z_entry": ze, "z_exit": zx}
    for w, ze, zx in product(
        [30, 60, 90, 120],
        [1.0, 1.5, 2.0],
        [-0.5, 0.0, 0.5],
    )
    if ze > zx   # entry threshold must be above exit threshold
]


@dataclass
class SKEWFoldResult:
    fold_num: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    best_skew_window: int
    best_z_entry: float
    best_z_exit: float
    is_sharpe: float
    oos_equity: pd.Series
    oos_returns: pd.Series
    oos_metrics: dict = field(default_factory=dict)


class SKEWContrarianEngine:
    """
    Walk-forward optimisation for the SKEW Contrarian Strategy.

    Parameters
    ----------
    train_months : int   In-sample window length. Default 12.
    test_months  : int   OOS window length. Default 3.
    fee          : float Fee fraction per position-unit traded. Default 0.001.
    slippage     : float Slippage fraction per unit. Default 0.0005.
    param_grid   : list[dict] or None  Parameter combos to search.
    """

    def __init__(
        self,
        train_months: int = 12,
        test_months: int = 3,
        fee: float = 0.0010,
        slippage: float = 0.0005,
        param_grid: list[dict] | None = None,
    ) -> None:
        self.train_months = train_months
        self.test_months = test_months
        self.fee = fee
        self.slippage = slippage
        self.param_grid = param_grid or DEFAULT_SKEW_PARAM_GRID

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        prices: pd.DataFrame,
        skew: pd.DataFrame,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[list[SKEWFoldResult], pd.Series, pd.Series]:
        """
        Execute walk-forward analysis.

        Returns
        -------
        folds        : list[SKEWFoldResult]
        oos_equity   : pd.Series  stitched OOS equity (starts at 1.0)
        naive_equity : pd.Series  full-period run with default params (window=60, entry=1.5, exit=0.0)
        """
        fold_configs = self._generate_folds(prices.index)
        if not fold_configs:
            raise ValueError(
                f"Not enough data for any fold. "
                f"Need ≥ {self.train_months + self.test_months} months."
            )

        folds: list[SKEWFoldResult] = []
        oos_returns_list: list[pd.Series] = []

        for i, (train_start, train_end, test_start, test_end) in enumerate(fold_configs):
            train_p = prices.loc[train_start:train_end]
            train_s = skew.loc[train_start:train_end]
            test_p  = prices.loc[test_start:test_end]
            test_s  = skew.loc[test_start:test_end]

            best_params, is_sharpe = self._optimise(train_p, train_s)
            oos_equity, oos_returns = run_skew_contrarian_backtest(
                test_p, test_s,
                fee=self.fee, slippage=self.slippage,
                **best_params,
            )
            oos_metrics = compute_metrics(oos_returns, oos_equity)

            folds.append(SKEWFoldResult(
                fold_num=i + 1,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                best_skew_window=best_params["skew_window"],
                best_z_entry=best_params["z_entry"],
                best_z_exit=best_params["z_exit"],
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
        naive_equity, _ = run_skew_contrarian_backtest(
            prices, skew, fee=self.fee, slippage=self.slippage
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
            test_end  = train_end  + pd.DateOffset(months=self.test_months)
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
        self, train_p: pd.DataFrame, train_s: pd.DataFrame
    ) -> tuple[dict, float]:
        best_sharpe = -np.inf
        best_params = self.param_grid[0]
        for params in self.param_grid:
            _, returns = run_skew_contrarian_backtest(
                train_p, train_s,
                fee=self.fee, slippage=self.slippage,
                **params,
            )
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
