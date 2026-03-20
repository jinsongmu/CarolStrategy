"""
Unit tests for src/data/data_aligner.py

Fixture data derived from spy_sample-1.csv:
  - Date: 2020-03-06
  - UNDERLYING_LAST at 09:30 ET: 292.97
  - 0DTE: EXPIRE_DATE == QUOTE_DATE
"""

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.optionsdx_loader import load_optionsdx
from src.data.data_aligner import DataAligner, DailySnapshot, _time_str_to_hours, _has_atm_strikes

SAMPLE_CSV = Path(__file__).parent.parent / "spy_sample-1.csv"
TRADE_DATE = "2020-03-06"


@pytest.fixture(scope="module")
def options_df():
    return load_optionsdx(SAMPLE_CSV, cache=False)


@pytest.fixture(scope="module")
def aligner_at_open():
    return DataAligner(entry_time="09:30", chain_tolerance_minutes=5.0)


@pytest.fixture(scope="module")
def snapshot(options_df, aligner_at_open):
    return aligner_at_open.build_snapshot(options_df, date=TRADE_DATE)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

class TestTimeStrToHours:
    def test_market_open(self):
        assert _time_str_to_hours("09:30") == pytest.approx(9.5)

    def test_nine_forty_five(self):
        assert _time_str_to_hours("09:45") == pytest.approx(9.75)

    def test_noon(self):
        assert _time_str_to_hours("12:00") == pytest.approx(12.0)

    def test_midnight(self):
        assert _time_str_to_hours("00:00") == pytest.approx(0.0)


class TestHasAtmStrikes:
    def test_true_when_atm_present(self):
        chain = pd.DataFrame({
            "strike": [285.0, 290.0, 292.0, 295.0, 300.0,
                       285.0, 290.0, 292.0, 295.0, 300.0],
            "option_type": ["call"] * 5 + ["put"] * 5,
        })
        assert _has_atm_strikes(chain, price=293.0) is True

    def test_false_when_no_near_strikes(self):
        chain = pd.DataFrame({
            "strike": [200.0, 210.0, 220.0, 200.0, 210.0],
            "option_type": ["call"] * 3 + ["put"] * 2,
        })
        assert _has_atm_strikes(chain, price=293.0) is False

    def test_false_when_only_calls_near_atm(self):
        chain = pd.DataFrame({
            "strike": [293.0, 293.0],
            "option_type": ["call", "call"],
        })
        assert _has_atm_strikes(chain, price=293.0) is False

    def test_false_when_only_puts_near_atm(self):
        chain = pd.DataFrame({
            "strike": [293.0, 293.0],
            "option_type": ["put", "put"],
        })
        assert _has_atm_strikes(chain, price=293.0) is False


# ---------------------------------------------------------------------------
# DailySnapshot dataclass
# ---------------------------------------------------------------------------

class TestDailySnapshot:
    def test_default_is_valid(self):
        snap = DailySnapshot(
            date=pd.Timestamp("2020-03-06"),
            entry_time="09:30",
            spx_price=293.0,
            chain=pd.DataFrame(),
        )
        assert snap.is_valid is True
        assert snap.invalid_reason == ""
        assert snap.signals == {}

    def test_invalid_snapshot(self):
        snap = DailySnapshot(
            date=pd.Timestamp("2020-03-06"),
            entry_time="09:30",
            spx_price=float("nan"),
            chain=pd.DataFrame(),
            is_valid=False,
            invalid_reason="No data",
        )
        assert not snap.is_valid
        assert "No data" in snap.invalid_reason


# ---------------------------------------------------------------------------
# DataAligner.build_snapshot
# ---------------------------------------------------------------------------

class TestBuildSnapshot:
    def test_returns_daily_snapshot(self, snapshot):
        assert isinstance(snapshot, DailySnapshot)

    def test_snapshot_is_valid(self, snapshot):
        assert snapshot.is_valid, f"Invalid: {snapshot.invalid_reason}"

    def test_date_matches_requested(self, snapshot):
        assert snapshot.date == pd.Timestamp(TRADE_DATE)

    def test_entry_time_stored(self, snapshot):
        assert snapshot.entry_time == "09:30"

    def test_spx_price_at_open(self, snapshot):
        assert math.isclose(snapshot.spx_price, 292.97, rel_tol=0.005)

    def test_chain_not_empty(self, snapshot):
        assert not snapshot.chain.empty

    def test_chain_is_0dte_only(self, snapshot):
        chain = snapshot.chain
        assert (chain["expiration"] == chain["quote_date"]).all()

    def test_chain_has_both_option_types(self, snapshot):
        types = set(snapshot.chain["option_type"].unique())
        assert types == {"call", "put"}

    def test_signals_dict_populated_when_provided(self, options_df):
        aligner = DataAligner(entry_time="09:30")
        custom_signals = {"rsi": 55.0, "adx": 18.0}
        snap = aligner.build_snapshot(options_df, TRADE_DATE,
                                      signals=custom_signals)
        assert snap.signals["rsi"] == 55.0
        assert snap.signals["adx"] == 18.0

    def test_signals_empty_by_default(self, snapshot):
        assert snapshot.signals == {}

    def test_invalid_date_returns_invalid_snapshot(self, options_df):
        aligner = DataAligner(entry_time="09:30")
        snap = aligner.build_snapshot(options_df, "2099-01-01")
        assert not snap.is_valid
        assert snap.invalid_reason != ""

    def test_chain_contains_atm_strike(self, snapshot):
        price = snapshot.spx_price
        near = snapshot.chain[
            snapshot.chain["strike"].between(price * 0.98, price * 1.02)
        ]
        assert len(near) > 0


# ---------------------------------------------------------------------------
# DataAligner.build_snapshots (full date range)
# ---------------------------------------------------------------------------

class TestBuildSnapshots:
    def test_returns_list(self, options_df, aligner_at_open):
        snapshots = aligner_at_open.build_snapshots(options_df)
        assert isinstance(snapshots, list)

    def test_one_snapshot_per_date(self, options_df, aligner_at_open):
        snapshots = aligner_at_open.build_snapshots(options_df)
        unique_dates = options_df["quote_date"].dt.normalize().unique()
        assert len(snapshots) == len(unique_dates)

    def test_snapshots_sorted_chronologically(self, options_df, aligner_at_open):
        snapshots = aligner_at_open.build_snapshots(options_df)
        dates = [s.date for s in snapshots]
        assert dates == sorted(dates)

    def test_with_signals_df(self, options_df, aligner_at_open):
        sig_df = pd.DataFrame(
            {"rsi": [62.0], "adx": [15.0]},
            index=[pd.Timestamp(TRADE_DATE)],
        )
        snapshots = aligner_at_open.build_snapshots(options_df, signals_df=sig_df)
        assert len(snapshots) == 1
        assert snapshots[0].signals["rsi"] == 62.0

    def test_all_snapshots_have_valid_flag(self, options_df, aligner_at_open):
        snapshots = aligner_at_open.build_snapshots(options_df)
        for snap in snapshots:
            assert isinstance(snap.is_valid, bool)
