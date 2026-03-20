"""
Walk-Forward Optimisation Engine
=================================

Algorithm
---------
1. Slice prices into rolling (train_months=12, test_months=3) folds,
   advancing by test_months each step.
2. For each fold:
   a. Grid-search RSI params on the IN-SAMPLE (training) window.
      Objective: maximise Sharpe ratio.
   b. Apply the winning params to the BLIND (test) window — no look-ahead.
   c. Collect the OOS return stream.
3. Stitch every OOS return stream end-to-end → one honest equity curve.

Risk model (enforced on every backtest call)
--------------------------------------------
  Exchange fee : 0.10%  per trade action
  Slippage     : 0.05%  per trade action
  Round-trip   : 0.30%  total

Default parameter search space (36 combinations)
-------------------------------------------------
  rsi_period   : [7, 10, 14, 21]
  rsi_oversold : [25, 30, 35]
  rsi_overbought: [60, 65, 70]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import numpy as np
import pandas as pd

from ..strategies.rsi_sma_strategy import RSISMAStrategy
from ..results.metrics import compute_metrics

_STRATEGY = RSISMAStrategy()

# ---------------------------------------------------------------------------
# Default parameter grid
# ---------------------------------------------------------------------------
DEFAULT_PARAM_GRID: list[dict] = [
    {"rsi_period": p, "rsi_entry_level": entry, "rsi_exit_level": exit_}
    for p, entry, exit_ in product(
        [7, 10, 14, 21],
        [40, 45, 50, 55],   # RSI level to cross UP through → BUY
        [40, 45, 50, 55],   # RSI level to cross DOWN through → SELL
    )
    if entry >= exit_  # entry level must be ≥ exit level for symmetric or momentum configs
]


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class FoldResult:
    fold_num: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    best_params: dict
    is_sharpe: float
    is_equity: pd.Series
    oos_equity: pd.Series
    oos_returns: pd.Series
    oos_metrics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class WalkForwardEngine:
    """
    Walk-forward optimisation with rolling train/test windows.

    Parameters
    ----------
    train_months : int   Length of each in-sample window.  Default 12.
    test_months  : int   Length of each out-of-sample window. Default 3.
    fee          : float Exchange fee fraction per trade action. Default 0.001.
    slippage     : float Slippage fraction per trade action. Default 0.0005.
    param_grid   : list[dict] or None
                         Param combos to grid-search. Defaults to DEFAULT_PARAM_GRID.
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
        self.param_grid = param_grid or DEFAULT_PARAM_GRID

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        prices: pd.DataFrame,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[list[FoldResult], pd.Series, pd.Series]:
        """
        Execute the full walk-forward analysis.

        Parameters
        ----------
        prices            : Daily OHLCV DataFrame indexed by date.
        progress_callback : Called as callback(fold_index, total_folds) after
                            each fold — drives st.progress in the UI.

        Returns
        -------
        folds        : list[FoldResult]  per-fold detail
        oos_equity   : pd.Series         stitched OOS equity (starts at 1.0)
        naive_equity : pd.Series         full-period run with default RSI(14/30/70)
                                         — the naïve in-sample baseline for comparison
        """
        fold_configs = self._generate_folds(prices.index)
        if not fold_configs:
            raise ValueError(
                f"Not enough data for any fold. "
                f"Need ≥ {self.train_months + self.test_months} months."
            )

        folds: list[FoldResult] = []
        oos_returns_list: list[pd.Series] = []

        for i, (train_start, train_end, test_start, test_end) in enumerate(fold_configs):
            train = prices.loc[train_start:train_end]
            test = prices.loc[test_start:test_end]

            best_params, is_sharpe, is_equity = self._optimise(train)

            oos_equity, oos_returns = _STRATEGY.run_backtest(
                test, fee=self.fee, slippage=self.slippage, **best_params
            )
            oos_metrics = compute_metrics(oos_returns, oos_equity)

            folds.append(
                FoldResult(
                    fold_num=i + 1,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    best_params=best_params,
                    is_sharpe=is_sharpe,
                    is_equity=is_equity,
                    oos_equity=oos_equity,
                    oos_returns=oos_returns,
                    oos_metrics=oos_metrics,
                )
            )
            oos_returns_list.append(oos_returns)

            if progress_callback:
                progress_callback(i + 1, len(fold_configs))

        oos_equity = _stitch_equity(oos_returns_list)

        # Naïve in-sample baseline: fixed RSI(14/30/70) on the full date range
        naive_equity, _ = _STRATEGY.run_backtest(
            prices, fee=self.fee, slippage=self.slippage
        )

        return folds, oos_equity, naive_equity

    def get_fold_count(self, prices: pd.DataFrame) -> int:
        """Return the number of folds that will be generated for `prices`."""
        return len(self._generate_folds(prices.index))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_folds(
        self, index: pd.DatetimeIndex
    ) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        """Return (train_start, train_end, test_start, test_end) for each fold."""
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
        self, train: pd.DataFrame
    ) -> tuple[dict, float, pd.Series]:
        """
        Grid-search param_grid on `train`.

        Returns (best_params, best_is_sharpe, best_is_equity).
        """
        best_sharpe = -np.inf
        best_params = self.param_grid[0]
        best_equity = pd.Series([1.0])

        for params in self.param_grid:
            equity, returns = _STRATEGY.run_backtest(
                train, fee=self.fee, slippage=self.slippage, **params
            )
            if returns.empty:
                continue
            sharpe = _sharpe(returns)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = params
                best_equity = equity

        return best_params, float(best_sharpe), best_equity


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _stitch_equity(returns_list: list[pd.Series]) -> pd.Series:
    """Chain OOS return streams into one cumulative equity curve."""
    if not returns_list:
        return pd.Series(dtype=float)
    combined = pd.concat(returns_list).sort_index()
    combined = combined[~combined.index.duplicated(keep="first")]
    equity = (1.0 + combined).cumprod()
    equity.name = "oos_equity"
    return equity


def _sharpe(returns: pd.Series, periods: int = 252) -> float:
    """Annualised Sharpe ratio (zero risk-free rate)."""
    std = returns.std()
    return float(returns.mean() / std * np.sqrt(periods)) if std > 0 else 0.0


def _snap_before(index: pd.DatetimeIndex, dt: pd.Timestamp) -> pd.Timestamp:
    """Last trading day on or before `dt`."""
    subset = index[index <= dt]
    return subset[-1] if len(subset) else index[0]


def _snap_after(index: pd.DatetimeIndex, dt: pd.Timestamp) -> pd.Timestamp:
    """First trading day on or after `dt`."""
    subset = index[index >= dt]
    return subset[0] if len(subset) else index[-1]
