"""
Unit tests for src/data/price_loader.py

Fixture data derived from spy_sample-1.csv:
  - Date: 2020-03-06
  - UNDERLYING_LAST at 09:30 ET: 292.97
  - Data spans 09:30 to 12:00 ET (at minimum)
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.optionsdx_loader import load_optionsdx
from src.data.price_loader import extract_price_from_chain, get_bar_at

SAMPLE_CSV = Path(__file__).parent.parent / "spy_sample-1.csv"


@pytest.fixture(scope="module")
def options_df():
    return load_optionsdx(SAMPLE_CSV, cache=False)


@pytest.fixture(scope="module")
def prices_1min(options_df):
    return extract_price_from_chain(options_df, freq="1min")


@pytest.fixture(scope="module")
def prices_5min(options_df):
    return extract_price_from_chain(options_df, freq="5min")


# ---------------------------------------------------------------------------
# extract_price_from_chain
# ---------------------------------------------------------------------------

class TestExtractPriceFromChain:
    def test_returns_dataframe(self, prices_1min):
        assert isinstance(prices_1min, pd.DataFrame)

    def test_required_columns(self, prices_1min):
        assert {"open", "high", "low", "close"}.issubset(set(prices_1min.columns))

    def test_index_is_datetime(self, prices_1min):
        assert pd.api.types.is_datetime64_any_dtype(prices_1min.index)

    def test_index_name(self, prices_1min):
        assert prices_1min.index.name == "datetime"

    def test_not_empty(self, prices_1min):
        assert len(prices_1min) > 0

    def test_prices_are_positive(self, prices_1min):
        assert (prices_1min["close"] > 0).all()

    def test_ohlc_consistency(self, prices_1min):
        """High >= Open, Close, Low; Low <= Open, Close."""
        assert (prices_1min["high"] >= prices_1min["open"]).all()
        assert (prices_1min["high"] >= prices_1min["close"]).all()
        assert (prices_1min["low"] <= prices_1min["open"]).all()
        assert (prices_1min["low"] <= prices_1min["close"]).all()

    def test_price_at_open_matches_underlying(self, prices_1min):
        # First bar at 09:30 should be close to 292.97
        open_bar = prices_1min.between_time("09:30", "09:30")
        assert not open_bar.empty
        close_price = open_bar["close"].iloc[0]
        assert abs(close_price - 292.97) < 1.0, (
            f"Expected ~292.97 but got {close_price}"
        )

    def test_no_volume_column(self, prices_1min):
        # volume is not available from options underlying_last ticks
        assert "volume" not in prices_1min.columns

    def test_5min_bars_fewer_than_1min(self, options_df):
        # Source data has 5-min snapshots; compare 5min vs 15min resampling
        prices_5min = extract_price_from_chain(options_df, freq="5min")
        prices_15min = extract_price_from_chain(options_df, freq="15min")
        assert len(prices_15min) < len(prices_5min)

    def test_5min_bars_ohlc_consistency(self, prices_5min):
        assert (prices_5min["high"] >= prices_5min["low"]).all()

    def test_index_is_sorted(self, prices_1min):
        assert prices_1min.index.is_monotonic_increasing

    def test_no_negative_prices(self, prices_1min):
        assert (prices_1min[["open", "high", "low", "close"]] > 0).all().all()


# ---------------------------------------------------------------------------
# get_bar_at
# ---------------------------------------------------------------------------

class TestGetBarAt:
    def test_exact_match(self, prices_1min):
        target = pd.Timestamp("2020-03-06 09:30:00")
        bar = get_bar_at(prices_1min, target, tolerance_minutes=1.0)
        assert isinstance(bar, pd.Series)
        assert "close" in bar.index

    def test_close_price_at_open(self, prices_1min):
        target = pd.Timestamp("2020-03-06 09:30:00")
        bar = get_bar_at(prices_1min, target)
        assert abs(bar["close"] - 292.97) < 1.0

    def test_nearest_match_within_tolerance(self, prices_1min):
        # 09:32 may not exist as a bar; should find 09:30 or 09:31
        target = pd.Timestamp("2020-03-06 09:32:30")
        bar = get_bar_at(prices_1min, target, tolerance_minutes=5.0)
        assert bar is not None

    def test_exceeds_tolerance_raises(self, prices_1min):
        # Request a time far outside the data range
        target = pd.Timestamp("2020-03-06 08:00:00")
        with pytest.raises(ValueError, match="Nearest bar"):
            get_bar_at(prices_1min, target, tolerance_minutes=5.0)

    def test_empty_dataframe_raises(self):
        empty = pd.DataFrame(columns=["open", "high", "low", "close"])
        empty.index = pd.DatetimeIndex([])
        with pytest.raises(ValueError, match="empty"):
            get_bar_at(empty, pd.Timestamp("2020-03-06 09:30:00"))

    def test_returns_series_with_ohlc(self, prices_1min):
        target = pd.Timestamp("2020-03-06 09:30:00")
        bar = get_bar_at(prices_1min, target)
        for col in ["open", "high", "low", "close"]:
            assert col in bar.index
