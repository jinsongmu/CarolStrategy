"""
DiscoveryRunner — manages Optuna studies for strategy discovery.

Studies are persisted to SQLite so searches can be paused and resumed.
"""

from __future__ import annotations

import logging
import os
from typing import Callable

import optuna
import pandas as pd

from src.discovery.search_space import config_summary

# Suppress verbose Optuna logging; errors still surface
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("optuna").setLevel(logging.WARNING)

_DEFAULT_STORAGE_DIR = "data/discovery"


class DiscoveryRunner:
    """
    Manages a single Optuna study for strategy discovery.

    Parameters
    ----------
    study_name    : Unique name for the study (also the SQLite filename stem).
    storage_dir   : Directory where the SQLite database is stored.
    direction     : "maximize" (default) or "minimize".
    """

    def __init__(
        self,
        study_name: str,
        storage_dir: str = _DEFAULT_STORAGE_DIR,
        direction: str = "maximize",
    ) -> None:
        self.study_name = study_name
        self.storage_dir = storage_dir
        self.direction = direction
        self._storage_url = self._make_storage_url()
        self._study: optuna.Study | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        objective_fn: Callable[[optuna.Trial], float],
        n_trials: int = 100,
        n_jobs: int = 1,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> optuna.Study:
        """
        Run or resume the Optuna study.

        Parameters
        ----------
        objective_fn     : Optuna objective function (from make_objective()).
        n_trials         : Total number of trials to run in this session.
        n_jobs           : Parallel jobs (1 = sequential, safe for Streamlit).
        progress_callback: Optional callback(completed, total) called after each trial.

        Returns
        -------
        The completed optuna.Study.
        """
        study = self._get_or_create_study()

        completed_before = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])

        def _wrapped_objective(trial: optuna.Trial) -> float:
            result = objective_fn(trial)
            if progress_callback is not None:
                completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
                progress_callback(completed, completed_before + n_trials)
            return result

        study.optimize(
            _wrapped_objective,
            n_trials=n_trials,
            n_jobs=n_jobs,
            show_progress_bar=False,
            catch=(Exception,),
        )
        self._study = study
        return study

    def load_existing(self) -> optuna.Study | None:
        """Load an existing study from SQLite, or return None if it doesn't exist."""
        try:
            study = optuna.load_study(
                study_name=self.study_name,
                storage=self._storage_url,
            )
            self._study = study
            return study
        except Exception:
            return None

    def get_top_k(self, k: int = 20) -> list[dict]:
        """
        Return the top-K completed trials as a list of dicts.

        Each dict contains:
          - rank, trial_number, value (OOS target metric)
          - All params (strategy config)
          - All user_attrs (OOS performance metrics)
          - summary (human-readable config string)
        """
        study = self._study
        if study is None:
            return []

        completed = [
            t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
        ]
        if not completed:
            return []

        maximize = self.direction == "maximize"
        completed.sort(key=lambda t: t.value, reverse=maximize)

        # Deduplicate: keep only the best-scoring trial per unique config summary
        seen: set[str] = set()
        unique: list = []
        for trial in completed:
            summary = config_summary(trial.params)
            if summary not in seen:
                seen.add(summary)
                unique.append(trial)
            if len(unique) == k:
                break

        # Assign group numbers: strategies with identical rounded metrics share a group
        def _metrics_fingerprint(trial: optuna.Trial) -> tuple:
            attrs = trial.user_attrs
            return (
                round(attrs.get("oos_sharpe", 0.0), 2),
                round(attrs.get("oos_cagr", 0.0), 3),
                round(attrs.get("oos_total_return", 0.0), 3),
                round(attrs.get("oos_max_drawdown", 0.0), 3),
            )

        fingerprint_to_group: dict[tuple, int] = {}
        group_counter = 0
        for trial in unique:
            fp = _metrics_fingerprint(trial)
            if fp not in fingerprint_to_group:
                group_counter += 1
                fingerprint_to_group[fp] = group_counter

        rows = []
        for rank, trial in enumerate(unique, start=1):
            row = {
                "rank": rank,
                "group": fingerprint_to_group[_metrics_fingerprint(trial)],
                "trial_number": trial.number,
                "value": trial.value,
            }
            row.update(trial.params)
            row.update(trial.user_attrs)
            row["summary"] = config_summary(trial.params)
            rows.append(row)

        # Re-sort so strategies in the same group sit adjacent
        # (primary: group rank order, secondary: within-group by rank)
        rows.sort(key=lambda r: (r["group"], r["rank"]))

        # Re-number rank sequentially after group sort
        for i, row in enumerate(rows, start=1):
            row["rank"] = i

        return rows

    def get_top_k_df(self, k: int = 20) -> pd.DataFrame:
        """Return top-K trials as a formatted DataFrame for display."""
        rows = self.get_top_k(k)
        if not rows:
            return pd.DataFrame()

        display_cols = [
            "rank", "group", "summary",
            "oos_sharpe", "oos_cagr", "oos_total_return",
            "oos_max_drawdown", "oos_win_rate", "oos_profit_factor",
            "oos_num_trades", "is_score", "value", "trial_number",
        ]
        df = pd.DataFrame(rows)
        # Only keep columns that exist
        cols = [c for c in display_cols if c in df.columns]
        return df[cols].set_index("rank")

    def study_exists(self) -> bool:
        """Return True if the SQLite database for this study already exists."""
        db_path = os.path.join(self.storage_dir, f"{self.study_name}.db")
        return os.path.exists(db_path)

    def n_completed(self) -> int:
        """Return the number of completed trials in the loaded/running study."""
        if self._study is None:
            loaded = self.load_existing()
            if loaded is None:
                return 0
        return len([
            t for t in self._study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        ])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_storage_url(self) -> str:
        os.makedirs(self.storage_dir, exist_ok=True)
        db_path = os.path.join(self.storage_dir, f"{self.study_name}.db")
        return f"sqlite:///{db_path}"

    def _get_or_create_study(self) -> optuna.Study:
        study = optuna.create_study(
            study_name=self.study_name,
            storage=self._storage_url,
            direction=self.direction,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        self._study = study
        return study
