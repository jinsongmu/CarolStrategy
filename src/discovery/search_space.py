"""
Search-space definitions for strategy discovery.

Each ``suggest_*`` function takes an Optuna ``Trial`` and returns a config dict
that can be passed directly to the corresponding backtest function.
"""

from __future__ import annotations

import optuna


def suggest_equity_config(trial: optuna.Trial, allowed_indicators: list[str] | None = None) -> dict:
    """
    Suggest a full configuration for the composite equity strategy.

    Parameters
    ----------
    trial : optuna.Trial
    allowed_indicators : list of indicator names to include in search, or None for all.
        Choices: "RSI", "MACD", "ROC", "BB_PCT", "VWAP"

    Returns
    -------
    dict with keys: primary_indicator, plus indicator-specific params,
    trend_filter, regime_filter, and their params.
    """
    all_indicators = ["RSI", "MACD", "ROC", "BB_PCT", "VWAP", "MFI"]
    if allowed_indicators:
        choices = [i for i in all_indicators if i in allowed_indicators]
    else:
        choices = all_indicators

    primary = trial.suggest_categorical("primary_indicator", choices)
    config: dict = {"primary_indicator": primary}

    if primary == "RSI":
        config["rsi_period"] = trial.suggest_int("rsi_period", 5, 30)
        config["rsi_entry_level"] = trial.suggest_float("rsi_entry_level", 40.0, 65.0)
        config["rsi_exit_level"] = trial.suggest_float("rsi_exit_level", 30.0, 60.0)

    elif primary == "MACD":
        fast = trial.suggest_int("macd_fast", 5, 20)
        slow = trial.suggest_int("macd_slow", fast + 5, 50)
        config["macd_fast"] = fast
        config["macd_slow"] = slow
        config["macd_signal"] = trial.suggest_int("macd_signal", 5, 15)

    elif primary == "ROC":
        config["roc_period"] = trial.suggest_int("roc_period", 5, 30)
        config["roc_entry_threshold"] = trial.suggest_float("roc_entry_threshold", 0.5, 5.0)

    elif primary == "BB_PCT":
        config["bb_period"] = trial.suggest_int("bb_period", 10, 50)
        config["bb_std"] = trial.suggest_float("bb_std", 1.0, 2.5)
        config["bb_entry_band"] = trial.suggest_float("bb_entry_band", 0.2, 0.5)

    elif primary == "VWAP":
        config["vwap_period"] = trial.suggest_int("vwap_period", 5, 50)

    elif primary == "MFI":
        config["mfi_period"] = trial.suggest_int("mfi_period", 7, 30)
        config["mfi_entry_level"] = trial.suggest_float("mfi_entry_level", 40.0, 65.0)
        config["mfi_exit_level"] = trial.suggest_float("mfi_exit_level", 30.0, 60.0)

    # Optional trend filter
    trend_filter = trial.suggest_categorical("trend_filter", ["SMA", "EMA", "None"])
    config["trend_filter"] = trend_filter
    if trend_filter != "None":
        config["trend_period"] = trial.suggest_int("trend_period", 10, 200)

    # Optional regime filter
    regime_filter = trial.suggest_categorical("regime_filter", ["VIX_THRESHOLD", "ADX", "None"])
    config["regime_filter"] = regime_filter
    if regime_filter == "VIX_THRESHOLD":
        config["vix_threshold"] = trial.suggest_float("vix_threshold", 15.0, 30.0)
    elif regime_filter == "ADX":
        config["adx_period"] = trial.suggest_int("adx_period", 7, 30)
        config["adx_threshold"] = trial.suggest_float("adx_threshold", 15.0, 35.0)

    return config


def suggest_vix_config(trial: optuna.Trial) -> dict:
    """Suggest parameters for the VIX Regime Switcher strategy."""
    vix_low = trial.suggest_float("vix_low", 10.0, 25.0)
    vix_high = trial.suggest_float("vix_high", vix_low + 2.0, 40.0)
    return {"vix_low": vix_low, "vix_high": vix_high}


def suggest_skew_config(trial: optuna.Trial) -> dict:
    """Suggest parameters for the SKEW Contrarian strategy."""
    skew_window = trial.suggest_int("skew_window", 20, 120)
    z_entry = trial.suggest_float("z_entry", 0.5, 3.0)
    z_exit = trial.suggest_float("z_exit", -1.0, z_entry - 0.25)
    return {"skew_window": skew_window, "z_entry": z_entry, "z_exit": z_exit}


def config_summary(config: dict) -> str:
    """Return a compact human-readable string for a config dict."""
    parts = []
    primary = config.get("primary_indicator", "")
    if primary == "RSI":
        parts.append(
            f"RSI({config['rsi_period']}) "
            f"entry={config['rsi_entry_level']:.0f} "
            f"exit={config['rsi_exit_level']:.0f}"
        )
    elif primary == "MACD":
        parts.append(
            f"MACD({config['macd_fast']},{config['macd_slow']},{config['macd_signal']})"
        )
    elif primary == "ROC":
        parts.append(
            f"ROC({config['roc_period']}) thr={config['roc_entry_threshold']:.1f}"
        )
    elif primary == "BB_PCT":
        parts.append(
            f"BB_PCT({config['bb_period']},std={config['bb_std']:.1f}) "
            f"band={config['bb_entry_band']:.2f}"
        )
    elif primary == "VWAP":
        parts.append(f"VWAP({config['vwap_period']})")
    elif primary == "MFI":
        parts.append(
            f"MFI({config['mfi_period']}) "
            f"entry={config['mfi_entry_level']:.0f} "
            f"exit={config['mfi_exit_level']:.0f}"
        )
    elif "vix_low" in config:
        parts.append(f"VIX({config['vix_low']:.1f}/{config['vix_high']:.1f})")
    elif "skew_window" in config:
        parts.append(
            f"SKEW(w={config['skew_window']} "
            f"z={config['z_entry']:.2f}/{config['z_exit']:.2f})"
        )

    tf = config.get("trend_filter", "None")
    if tf != "None":
        parts.append(f"AND {tf}({config.get('trend_period', '?')})")

    rf = config.get("regime_filter", "None")
    if rf == "VIX_THRESHOLD":
        parts.append(f"AND VIX<{config.get('vix_threshold', '?'):.0f}")
    elif rf == "ADX":
        parts.append(
            f"AND ADX({config.get('adx_period', '?')})<{config.get('adx_threshold', '?'):.0f}"
        )

    return " ".join(parts) if parts else str(config)
