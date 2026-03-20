"""Abstract base class for all strategy implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseStrategy(ABC):
    """
    Minimal interface every strategy must implement.

    Class-level cost constants are the project defaults; subclasses may
    override, and run_backtest() always accepts explicit fee/slippage args.
    """

    FEE: float = 0.0010       # 0.10% exchange fee per trade action
    SLIPPAGE: float = 0.0005  # 0.05% slippage per trade action

    @abstractmethod
    def generate_signals(self, prices: pd.DataFrame, **params) -> pd.DataFrame:
        """
        Compute indicator and signal columns and return an enriched DataFrame.

        The returned DataFrame must include a 'signal' column:
            +1  enter long
            -1  exit / enter short
             0  hold / no action
        """

    @abstractmethod
    def run_backtest(
        self,
        prices: pd.DataFrame,
        fee: float = FEE,
        slippage: float = SLIPPAGE,
        **params,
    ) -> tuple[pd.Series, pd.Series]:
        """
        Simulate the strategy on `prices`.

        Returns
        -------
        equity : pd.Series
            Cumulative equity curve starting at 1.0, indexed by date.
        returns : pd.Series
            Daily net returns after fees and slippage, indexed by date.
        """
