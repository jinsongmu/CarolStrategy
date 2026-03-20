"""
Unit tests for src/data/optionsdx_loader.py

Fixture data is derived from spy_sample-1.csv:
  - Single trading date: 2020-03-06
  - UNDERLYING_LAST at 09:30 ET: 292.97
  - 0DTE rows: EXPIRE_DATE == QUOTE_DATE == 2020-03-06  (DTE ≈ 0.27)
  - Non-0DTE rows: EXPIRE_DATE in future years (e.g. 2022-xx-xx)
"""

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

# Make src importable without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.optionsdx_loader import (
    filter_0dte,
    get_chain_at,
    load_optionsdx,
)

SAMPLE_CSV = Path(__file__).parent.parent / "spy_sample-1.csv"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def full_df():
    """Load the full sample file once per test module (no caching)."""
    return load_optionsdx(SAMPLE_CSV, cache=False)


@pytest.fixture(scope="module")
def df_0dte(full_df):
    return filter_0dte(full_df)


# ---------------------------------------------------------------------------
# load_optionsdx — schema
# ---------------------------------------------------------------------------

class TestLoadOptionsDx:
    REQUIRED_COLS = {
        "quote_date", "quote_readtime", "quote_unixtime", "quote_time_hours",
        "underlying_last", "expiration", "dte", "strike",
        "option_type", "bid", "ask", "mid",
        "delta", "gamma", "vega", "theta", "iv",
    }

    def test_returns_dataframe(self, full_df):
        assert isinstance(full_df, pd.DataFrame)

    def test_required_columns_present(self, full_df):
        missing = self.REQUIRED_COLS - set(full_df.columns)
        assert not missing, f"Missing columns: {missing}"

    def test_option_type_values(self, full_df):
        assert set(full_df["option_type"].unique()) == {"call", "put"}

    def test_quote_date_is_datetime(self, full_df):
        assert pd.api.types.is_datetime64_any_dtype(full_df["quote_date"])

    def test_expiration_is_datetime(self, full_df):
        assert pd.api.types.is_datetime64_any_dtype(full_df["expiration"])

    def test_strike_is_numeric(self, full_df):
        assert pd.api.types.is_numeric_dtype(full_df["strike"])

    def test_mid_equals_bid_ask_average(self, full_df):
        sample = full_df.dropna(subset=["bid", "ask"]).head(200)
        expected_mid = (sample["bid"] + sample["ask"]) / 2
        pd.testing.assert_series_equal(
            sample["mid"].reset_index(drop=True),
            expected_mid.reset_index(drop=True),
            check_names=False,
        )

    def test_no_duplicate_common_columns(self, full_df):
        assert full_df.columns.duplicated().sum() == 0

    def test_underlying_last_in_expected_range(self, full_df):
        # SPY was ~290-300 on 2020-03-06
        valid = full_df["underlying_last"].dropna()
        assert (valid > 200).all()
        assert (valid < 400).all()

    def test_single_trading_date(self, full_df):
        dates = full_df["quote_date"].dt.normalize().unique()
        assert len(dates) == 1
        assert str(dates[0])[:10] == "2020-03-06"


# ---------------------------------------------------------------------------
# filter_0dte
# ---------------------------------------------------------------------------

class TestFilter0DTE:
    def test_returns_only_0dte_rows(self, df_0dte):
        assert (df_0dte["expiration"] == df_0dte["quote_date"]).all()

    def test_0dte_rows_not_empty(self, df_0dte):
        assert len(df_0dte) > 0

    def test_0dte_dte_less_than_one(self, df_0dte):
        assert (df_0dte["dte"] < 1.0).all()

    def test_non_0dte_rows_excluded(self, full_df, df_0dte):
        non_0dte_count = (full_df["expiration"] != full_df["quote_date"]).sum()
        assert non_0dte_count > 0, "Sample should contain non-0DTE rows"
        assert len(df_0dte) < len(full_df)

    def test_both_option_types_present(self, df_0dte):
        assert "call" in df_0dte["option_type"].values
        assert "put" in df_0dte["option_type"].values


# ---------------------------------------------------------------------------
# get_chain_at — time-based snapshot selection
# ---------------------------------------------------------------------------

class TestGetChainAt:
    TRADE_DATE = "2020-03-06"

    def test_exact_time_match(self, full_df):
        # 9.5 = 09:30 ET, which is present in the sample
        chain = get_chain_at(full_df, self.TRADE_DATE, time_hours=9.5)
        assert not chain.empty
        assert (chain["quote_time_hours"] == 9.5).all()

    def test_underlying_price_at_open(self, full_df):
        chain = get_chain_at(full_df, self.TRADE_DATE, time_hours=9.5)
        price = chain["underlying_last"].iloc[0]
        assert math.isclose(price, 292.97, rel_tol=1e-4)

    def test_returns_all_option_types(self, full_df):
        chain = get_chain_at(full_df, self.TRADE_DATE, time_hours=9.5)
        assert {"call", "put"}.issubset(set(chain["option_type"].unique()))

    def test_nearest_time_within_tolerance(self, full_df):
        # 8.0h is 08:00 pre-market; nearest snapshot is 09:30 (90 min away)
        # default tolerance is 5 min — should raise
        with pytest.raises(ValueError, match="Nearest snapshot"):
            get_chain_at(full_df, self.TRADE_DATE, time_hours=8.0,
                         tolerance_minutes=5.0)

    def test_nearest_time_with_wider_tolerance(self, full_df):
        # With 10-min tolerance, 09:36 maps to nearest available snapshot
        chain = get_chain_at(full_df, self.TRADE_DATE, time_hours=9.6,
                             tolerance_minutes=10.0)
        assert not chain.empty

    def test_invalid_date_raises(self, full_df):
        with pytest.raises(ValueError, match="No data for date"):
            get_chain_at(full_df, "2099-01-01", time_hours=9.5)

    def test_all_rows_share_same_snapshot_time(self, full_df):
        chain = get_chain_at(full_df, self.TRADE_DATE, time_hours=9.5)
        assert chain["quote_time_hours"].nunique() == 1


# ---------------------------------------------------------------------------
# Strike coverage
# ---------------------------------------------------------------------------

class TestStrikeCoverage:
    def test_strikes_are_positive(self, df_0dte):
        assert (df_0dte["strike"] > 0).all()

    def test_atm_strikes_present(self, full_df):
        """At least one strike within 2% of the underlying price at open."""
        chain = get_chain_at(full_df, "2020-03-06", time_hours=9.5)
        price = chain["underlying_last"].iloc[0]
        near = chain[chain["strike"].between(price * 0.98, price * 1.02)]
        assert len(near) > 0, "No near-ATM strikes found"

    def test_strike_range_reasonable(self, df_0dte):
        # SPY strikes on 2020-03-06 should span a sensible range around ~293
        assert df_0dte["strike"].min() < 290
        assert df_0dte["strike"].max() > 290
