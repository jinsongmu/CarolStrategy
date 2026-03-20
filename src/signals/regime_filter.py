"""
VIXRegimeFilter — gates trading based on the VIX level.

Usage
-----
    vix_series = pd.Series(...)          # daily VIX close, indexed by date
    filt = VIXRegimeFilter(max_vix=30)

    # per-day check
    filt.is_tradeable(vix_value)         # -> bool

    # bulk filter on DailySnapshot list
    snapshots = filt.filter_snapshots(snapshots, vix_series)
"""

from __future__ import annotations

import pandas as pd

from ..data.data_aligner import DailySnapshot


class VIXRegimeFilter:
    """
    Marks DailySnapshots as invalid when the VIX exceeds a threshold.

    Parameters
    ----------
    max_vix : float
        Maximum allowable VIX level. Days with VIX > max_vix are skipped.
        Default 30.
    """

    def __init__(self, max_vix: float = 30.0) -> None:
        self.max_vix = max_vix

    def is_tradeable(self, vix: float) -> bool:
        """Return True if `vix` is within the allowed range."""
        return vix <= self.max_vix

    def filter_snapshots(
        self,
        snapshots: list[DailySnapshot],
        vix_series: pd.Series,
    ) -> list[DailySnapshot]:
        """
        Return snapshots with VIX-filtered days marked as invalid.

        Parameters
        ----------
        snapshots : list[DailySnapshot]
            Output of DataAligner.build_snapshots().
        vix_series : pd.Series
            Daily VIX close prices indexed by pd.Timestamp (normalised dates).
            Missing dates are treated as tradeable (filter is not applied).

        Returns
        -------
        list[DailySnapshot]
            Same list length; snapshots on high-VIX days have is_valid=False
            and an explanatory invalid_reason.
        """
        result = []
        for snap in snapshots:
            if not snap.is_valid:
                result.append(snap)
                continue

            date = pd.Timestamp(snap.date).normalize()
            if date not in vix_series.index:
                result.append(snap)
                continue

            vix_val = float(vix_series.loc[date])
            if not self.is_tradeable(vix_val):
                snap.is_valid = False
                snap.invalid_reason = (
                    f"VIX {vix_val:.1f} exceeds max_vix={self.max_vix}"
                )
            result.append(snap)

        return result
