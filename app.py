"""
Walk-Forward Backtesting Dashboard
====================================

Run with:
    streamlit run app.py
"""

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.data.schwab_loader import load_ticker
from src.backtest.walk_forward import WalkForwardEngine
from src.backtest.vix_regime_engine import VIXRegimeEngine
from src.backtest.iron_condor_engine import IronCondorEngine
from src.backtest.skew_engine import SKEWContrarianEngine
from src.results.metrics import compute_metrics
from src.strategies.covered_call import run_covered_call_backtest
from src.strategies.vix_regime import run_vix_regime_backtest, build_regime_series
from src.strategies.iron_condor import run_iron_condor_backtest
from src.strategies.skew_contrarian import run_skew_contrarian_backtest, build_zscore_series
from src.strategies.composite_strategy import run_composite_backtest
from src.discovery.objective import make_objective
from src.discovery.runner import DiscoveryRunner
from src.discovery.search_space import config_summary

# ---------------------------------------------------------------------------
# Page config  (must be the very first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Strategy Backtester",
    page_icon="📈",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Shared metric helpers
# ---------------------------------------------------------------------------
def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"

def _ratio(v: float) -> str:
    return f"{v:.3f}" if v != float("inf") else "∞"

def _delta_pct(a: float, b: float) -> str:
    return f"{(a - b) * 100:+.2f} pp"

def _delta_ratio(a: float, b: float) -> str:
    return f"{a - b:+.3f}"

# ---------------------------------------------------------------------------
# Sidebar — experiment selector at the top, then experiment-specific config
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📈 Strategy Backtester")
    st.divider()

    experiment = st.radio(
        "Select Experiment",
        ["RSI Walk-Forward", "Covered Call", "VIX Regime", "Iron Condor", "SKEW Contrarian", "Strategy Discovery"],
        label_visibility="visible",
    )
    st.divider()

    # ----------------------------------------------------------------
    # RSI Walk-Forward config
    # ----------------------------------------------------------------
    if experiment == "RSI Walk-Forward":
        st.subheader("Data")
        rsi_ticker = st.text_input(
            "Ticker", value="^GSPC", key="rsi_ticker",
            help="Ticker symbol (e.g. ^GSPC for SPX, ^NDX for Nasdaq-100, SPY for ETF)",
        )
        rsi_start = st.date_input("Start Date", value=date(2024, 1, 1), key="rsi_start")
        rsi_end   = st.date_input("End Date",   value=date.today(),      key="rsi_end")

        st.divider()
        st.subheader("Walk-Forward Windows")
        train_months = st.slider("Training window (months)", 6, 24, 12, key="rsi_train")
        test_months  = st.slider("Blind test window (months)", 1, 6, 3,  key="rsi_test")

        st.divider()
        st.subheader("Cost Model")
        rsi_fee = st.number_input(
            "Exchange fee per trade (%)", value=0.10, step=0.01, format="%.2f", key="rsi_fee"
        )
        rsi_slip = st.number_input(
            "Slippage per trade (%)", value=0.05, step=0.01, format="%.2f", key="rsi_slip"
        )
        st.caption(
            f"Round-trip cost: **{(rsi_fee + rsi_slip) * 2:.2f}%** "
            f"(entry + exit, each deducted separately)"
        )

        st.divider()
        run_rsi_btn = st.button(
            "▶ Run Walk-Forward Analysis", use_container_width=True,
            type="primary", key="rsi_run",
        )

    # ----------------------------------------------------------------
    # Covered Call config
    # ----------------------------------------------------------------
    elif experiment == "Covered Call":
        st.subheader("Data")
        cc_ticker = st.text_input(
            "Ticker", value="^GSPC", key="cc_ticker",
            help="Ticker symbol. VIX (^VIX) is used as IV proxy regardless of ticker.",
        )
        cc_start = st.date_input("Start Date", value=date(2020, 1, 1), key="cc_start")
        cc_end   = st.date_input("End Date",   value=date.today(),     key="cc_end")
        st.caption("ℹ️ ^VIX is used as implied-volatility proxy for all tickers.")

        st.divider()
        st.subheader("Option Parameters")
        delta_target = st.slider(
            "Call delta (target Δ)", 0.10, 0.50, 0.30, step=0.05, key="cc_delta",
            help="Delta of the OTM call sold each month. 0.30 ≈ 30% chance of exercise.",
        )
        dte = st.slider(
            "Days to expiration (DTE)", 14, 45, 30, key="cc_dte",
            help="Calendar days each short call is held before expiry.",
        )

        st.divider()
        st.subheader("IV Filter (optional)")
        iv_filter = st.toggle(
            "Sell only when IV is picking up",
            value=False, key="cc_iv_filter",
            help=(
                "When enabled, a call is only written if VIX on the entry day is above "
                "its rolling mean. Skipped months hold the underlying naked. "
                "Results are shown alongside the standard covered call for comparison."
            ),
        )
        iv_window = st.slider(
            "IV rolling window (trading days)", 5, 60, 10, key="cc_iv_window",
            help="Number of trading days used to compute the VIX rolling mean.",
            disabled=not iv_filter,
        )

        st.divider()
        st.subheader("Cost Model")
        cc_fee = st.number_input(
            "Exchange fee per trade (%)", value=0.10, step=0.01, format="%.2f", key="cc_fee"
        )
        cc_slip = st.number_input(
            "Slippage per trade (%)", value=0.05, step=0.01, format="%.2f", key="cc_slip"
        )

        st.divider()
        run_cc_btn = st.button(
            "▶ Run Covered Call Backtest", use_container_width=True,
            type="primary", key="cc_run",
        )

    # ----------------------------------------------------------------
    # VIX Regime config
    # ----------------------------------------------------------------
    elif experiment == "VIX Regime":
        st.subheader("Data")
        vr_ticker = st.text_input(
            "Ticker", value="^GSPC", key="vr_ticker",
            help="Underlying to trade. VIX (^VIX) drives regime assignment regardless of ticker.",
        )
        vr_start = st.date_input("Start Date", value=date(2018, 1, 1), key="vr_start")
        vr_end   = st.date_input("End Date",   value=date.today(),     key="vr_end")
        st.caption("ℹ️ ^VIX drives regime assignment for all tickers.")

        st.divider()
        st.subheader("Default VIX Thresholds")
        st.caption("Walk-forward will optimise these; values below set the naïve baseline.")
        vr_low  = st.slider("Low / Mid boundary (VIX)", 10, 25, 15, key="vr_low",
                            help="Below this → 100% long.")
        vr_high = st.slider("Mid / High boundary (VIX)", vr_low + 1, 40, 25, key="vr_high",
                            help="At or above this → flat (cash).")
        st.caption(
            f"Low VIX < **{vr_low}** → 100% · "
            f"**{vr_low}**–**{vr_high}** → 50% · "
            f"≥ **{vr_high}** → 0%"
        )

        st.divider()
        st.subheader("Walk-Forward Windows")
        vr_train = st.slider("Training window (months)", 6, 36, 12, key="vr_train")
        vr_test  = st.slider("Blind test window (months)", 1, 6, 3,  key="vr_test")

        st.divider()
        st.subheader("Cost Model")
        vr_fee  = st.number_input(
            "Exchange fee per trade (%)", value=0.10, step=0.01, format="%.2f", key="vr_fee"
        )
        vr_slip = st.number_input(
            "Slippage per trade (%)", value=0.05, step=0.01, format="%.2f", key="vr_slip"
        )

        st.divider()
        run_vr_btn = st.button(
            "▶ Run VIX Regime Backtest", use_container_width=True,
            type="primary", key="vr_run",
        )

    # ----------------------------------------------------------------
    # Iron Condor config
    # ----------------------------------------------------------------
    elif experiment == "Iron Condor":
        st.subheader("Data")
        ic_ticker = st.text_input(
            "Ticker", value="^GSPC", key="ic_ticker",
            help="Underlying ticker. ^VIX is used as IV proxy regardless of ticker.",
        )
        ic_start = st.date_input("Start Date", value=date(2020, 1, 1), key="ic_start")
        ic_end   = st.date_input("End Date",   value=date.today(),     key="ic_end")
        st.caption("ℹ️ ^VIX/100 is used as annualised IV for Black-Scholes pricing.")

        st.divider()
        st.subheader("Iron Condor Parameters")
        ic_call_delta = st.slider(
            "Short call delta (Δ)", 0.10, 0.40, 0.20, step=0.05, key="ic_call_delta",
            help="Delta of the OTM call sold. Smaller = further OTM.",
        )
        ic_put_delta = st.slider(
            "Short put |delta| (|Δ|)", 0.10, 0.40, 0.20, step=0.05, key="ic_put_delta",
            help="Absolute delta of the OTM put sold. Smaller = further OTM.",
        )
        ic_wing_width = st.number_input(
            "Wing width (strike points)", value=50.0, step=10.0, format="%.0f", key="ic_wing",
            help="Distance in price points from the short to the long wing strike.",
        )
        ic_dte = st.slider("Days to expiration (DTE)", 14, 45, 30, key="ic_dte")

        st.divider()
        st.subheader("Exit Rules")
        ic_profit_target = st.slider(
            "Profit target (% of credit)", 0.25, 0.75, 0.50, step=0.25, key="ic_pt",
            help="Close early when P&L ≥ this fraction of the initial credit received.",
        )
        ic_loss_limit = st.slider(
            "Loss limit (× credit received)", 1.0, 3.0, 2.0, step=0.5, key="ic_ll",
            help="Stop out when loss reaches this multiple of the initial credit.",
        )

        st.divider()
        st.subheader("Walk-Forward Windows")
        ic_train = st.slider("Training window (months)", 6, 36, 12, key="ic_train")
        ic_test  = st.slider("Blind test window (months)", 1, 6, 3,  key="ic_test")

        st.divider()
        st.subheader("Cost Model")
        ic_fee  = st.number_input(
            "Exchange fee per leg (%)", value=0.10, step=0.01, format="%.2f", key="ic_fee"
        )
        ic_slip = st.number_input(
            "Slippage per leg (%)", value=0.05, step=0.01, format="%.2f", key="ic_slip"
        )
        st.caption("Applied per option leg (4 legs × open + close = 8 actions per cycle).")

        st.divider()
        run_ic_btn = st.button(
            "▶ Run Iron Condor Backtest", use_container_width=True,
            type="primary", key="ic_run",
        )

    # ----------------------------------------------------------------
    # SKEW Contrarian config
    # ----------------------------------------------------------------
    elif experiment == "SKEW Contrarian":
        st.subheader("Data")
        sk_ticker = st.text_input(
            "Ticker", value="^GSPC", key="sk_ticker",
            help="Underlying to trade. ^SKEW is always used as the sentiment signal.",
        )
        sk_start = st.date_input("Start Date", value=date(2015, 1, 1), key="sk_start")
        sk_end   = st.date_input("End Date",   value=date.today(),     key="sk_end")
        st.caption(
            "ℹ️ Uses CBOE SKEW Index (^SKEW) as an options-sentiment proxy. "
            "High SKEW = heavy OTM put buying (fear) → contrarian buy signal."
        )

        st.divider()
        st.subheader("Signal Parameters")
        sk_window = st.slider(
            "Z-score rolling window (days)", 20, 150, 60, step=10, key="sk_window",
            help="Number of days used to compute mean and std of SKEW for the Z-score.",
        )
        sk_z_entry = st.slider(
            "Entry Z-score threshold", 0.5, 3.0, 1.5, step=0.25, key="sk_entry",
            help="Go 100% long when SKEW Z-score rises above this level (extreme fear).",
        )
        sk_z_exit = st.slider(
            "Exit Z-score threshold", -1.5, 1.0, 0.0, step=0.25, key="sk_exit",
            help="Go flat when SKEW Z-score falls below this level (complacency).",
        )
        if sk_z_exit >= sk_z_entry:
            st.warning("Exit threshold must be below entry threshold.")

        st.divider()
        st.subheader("Walk-Forward Windows")
        sk_train = st.slider("Training window (months)", 6, 36, 12, key="sk_train")
        sk_test  = st.slider("Blind test window (months)", 1, 6, 3,  key="sk_test")

        st.divider()
        st.subheader("Cost Model")
        sk_fee  = st.number_input(
            "Exchange fee per trade (%)", value=0.10, step=0.01, format="%.2f", key="sk_fee"
        )
        sk_slip = st.number_input(
            "Slippage per trade (%)", value=0.05, step=0.01, format="%.2f", key="sk_slip"
        )

        st.divider()
        run_sk_btn = st.button(
            "▶ Run SKEW Contrarian Backtest", use_container_width=True,
            type="primary", key="sk_run",
        )

    # ----------------------------------------------------------------
    # Strategy Discovery config
    # ----------------------------------------------------------------
    elif experiment == "Strategy Discovery":
        st.subheader("Data")
        disc_ticker = st.text_input(
            "Ticker", value="^GSPC", key="disc_ticker",
            help="Underlying to trade. VIX and SKEW are loaded automatically as needed.",
        )
        disc_start = st.date_input("Start Date", value=date(2018, 1, 1), key="disc_start")
        disc_end   = st.date_input("End Date",   value=date.today(),     key="disc_end")

        st.divider()
        st.subheader("Strategy Type")
        disc_strategy_type = st.selectbox(
            "Strategy to discover",
            ["Equity Long-Only", "VIX Regime", "SKEW Contrarian"],
            key="disc_type",
        )

        if disc_strategy_type == "Equity Long-Only":
            st.caption("Searches indicator combinations + trend/regime filters.")
            disc_indicators = st.multiselect(
                "Primary indicators to include",
                ["RSI", "MACD", "ROC", "BB_PCT", "VWAP", "MFI"],
                default=["RSI", "MACD", "ROC", "BB_PCT", "VWAP", "MFI"],
                key="disc_indicators",
            )

        st.divider()
        st.subheader("Search Settings")
        disc_target = st.selectbox(
            "Optimise for",
            ["sharpe", "cagr", "total_return"],
            key="disc_target",
        )
        disc_n_trials = st.slider(
            "Number of trials", 20, 500, 100, step=10, key="disc_n_trials",
            help="More trials = better search but slower. 100 is usually a good starting point.",
        )
        disc_train_pct = st.slider(
            "Training split (%)", 60, 85, 70, key="disc_train_pct",
            help="Percentage of data used for in-sample optimisation.",
        )

        st.divider()
        st.subheader("Cost Model")
        disc_fee  = st.number_input(
            "Fee per trade (%)", value=0.10, step=0.01, format="%.2f", key="disc_fee"
        )
        disc_slip = st.number_input(
            "Slippage per trade (%)", value=0.05, step=0.01, format="%.2f", key="disc_slip"
        )

        st.divider()
        st.subheader("Account")
        disc_initial_capital = st.number_input(
            "Starting capital ($)", value=100_000, step=10_000,
            min_value=1_000, format="%d", key="disc_capital",
            help="Simulated account balance at the start of the backtest.",
        )

        st.divider()
        st.subheader("Study")
        _default_study_name = (
            f"{disc_ticker.replace('^', '').lower()}"
            f"_{disc_target}"
            f"_{date.today().strftime('%Y%m%d')}"
        )
        disc_study_name = st.text_input(
            "Study name", value=_default_study_name, key="disc_study_name",
            help="Results are saved to data/discovery/<name>.db for resuming.",
        )

        st.divider()
        run_disc_btn = st.button(
            "▶ Run Discovery", use_container_width=True,
            type="primary", key="disc_run",
        )
        load_disc_btn = st.button(
            "📂 Load Previous Results", use_container_width=True,
            key="disc_load",
        )

# ===========================================================================
# EXPERIMENT 1 — RSI Walk-Forward
# ===========================================================================
if experiment == "RSI Walk-Forward":
    st.title("RSI Walk-Forward Backtester")
    st.caption(
        f"Ticker: **{rsi_ticker}** · "
        "Strategy: RSI crossover + 20-period SMA filter · "
        "Optimisation: rolling train/test · "
        "Curve-fit protection via strict OOS stitching"
    )

    if not run_rsi_btn:
        st.info("Configure parameters in the sidebar, then click **▶ Run Walk-Forward Analysis**.")
        st.stop()

    # 1. Load data
    with st.spinner(f"Fetching {rsi_ticker} daily data from Schwab…"):
        try:
            prices = load_ticker(
                rsi_ticker,
                start=rsi_start.strftime("%Y-%m-%d"),
                end=rsi_end.strftime("%Y-%m-%d"),
            )
        except Exception as exc:
            st.error(f"Data load failed: {exc}")
            st.stop()

    st.success(
        f"Loaded **{len(prices):,} trading days** "
        f"({prices.index[0].date()} → {prices.index[-1].date()})"
    )

    # 2. Walk-forward with live progress bar
    st.subheader("Walk-Forward Optimisation Progress")
    engine = WalkForwardEngine(
        train_months=train_months,
        test_months=test_months,
        fee=rsi_fee / 100,
        slippage=rsi_slip / 100,
    )
    n_folds = engine.get_fold_count(prices)
    if n_folds == 0:
        st.error(
            f"Not enough history for any fold. "
            f"Need at least {train_months + test_months} months of data."
        )
        st.stop()

    progress_bar = st.progress(0, text=f"Processing fold 0 / {n_folds}…")

    def _on_progress(done: int, total: int) -> None:
        progress_bar.progress(done / total, text=f"Processing fold {done} / {total}…")

    folds, oos_equity, naive_equity = engine.run(prices, progress_callback=_on_progress)
    progress_bar.progress(1.0, text=f"Complete — {n_folds} fold(s) processed.")

    # 3. Gantt chart
    st.subheader("Walk-Forward Windows")
    gantt_rows = []
    for f in folds:
        gantt_rows.extend([
            {"Fold": f"Fold {f.fold_num}", "Start": f.train_start, "Finish": f.train_end,
             "Type": "Training (In-Sample)"},
            {"Fold": f"Fold {f.fold_num}", "Start": f.test_start,  "Finish": f.test_end,
             "Type": "Blind Test (OOS)"},
        ])
    fig_gantt = px.timeline(
        pd.DataFrame(gantt_rows),
        x_start="Start", x_end="Finish", y="Fold", color="Type",
        color_discrete_map={
            "Training (In-Sample)": "#4C72B0",
            "Blind Test (OOS)": "#FF8C00",
        },
        title="Walk-Forward Window Layout",
    )
    fig_gantt.update_yaxes(autorange="reversed")
    fig_gantt.update_layout(
        legend_title_text="",
        xaxis_title="Date",
        height=max(300, 120 + n_folds * 55),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(fig_gantt, use_container_width=True)

    # 4. Metrics comparison
    st.subheader("Performance Comparison")
    with st.expander("How to read these numbers"):
        st.markdown(
            """
**Naïve In-Sample** uses fixed RSI(14) parameters on the *entire* date range — the same data
the strategy was implicitly designed around. Its metrics are likely optimistic because the
parameters were never tested on data they hadn't already seen.

**Walk-Forward OOS** is the honest number. Each fold trains on 12 months of history, picks the
best RSI parameters, then applies them blindly to the *next* 3 months it has never seen. Those
blind-test segments are stitched end-to-end to form one continuous equity curve.

**What to look for:**
- If OOS metrics are close to in-sample → the strategy is robust; the edge is real.
- A large drop in OOS Sharpe or return → the in-sample result was curve-fit and unlikely to hold live.
- The delta annotations (↑/↓) show how Walk-Forward OOS compares to the naïve baseline.
            """
        )
    naive_metrics = compute_metrics(naive_equity.pct_change().fillna(0), naive_equity)
    oos_metrics   = compute_metrics(oos_equity.pct_change().fillna(0),   oos_equity)

    col_is, col_oos = st.columns(2)
    with col_is:
        st.markdown("#### 📊 Naïve In-Sample  *(RSI 14 / level 50, full period)*")
        st.metric("Total Return",  _pct(naive_metrics["total_return"]))
        st.metric("CAGR",          _pct(naive_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(naive_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(naive_metrics["max_drawdown"]))
        st.metric("Win Rate",      _pct(naive_metrics["win_rate"]))
        st.metric("Profit Factor", _ratio(naive_metrics["profit_factor"]))
        st.metric("Num Trades",    str(naive_metrics["num_trades"]))

    with col_oos:
        st.markdown("#### 🔒 Walk-Forward OOS  *(stitched blind-test folds)*")
        st.metric("Total Return",  _pct(oos_metrics["total_return"]),
                  delta=_delta_pct(oos_metrics["total_return"], naive_metrics["total_return"]))
        st.metric("CAGR",          _pct(oos_metrics["cagr"]),
                  delta=_delta_pct(oos_metrics["cagr"], naive_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(oos_metrics["sharpe"]),
                  delta=_delta_ratio(oos_metrics["sharpe"], naive_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(oos_metrics["max_drawdown"]),
                  delta=_delta_pct(oos_metrics["max_drawdown"], naive_metrics["max_drawdown"]),
                  delta_color="inverse")
        st.metric("Win Rate",      _pct(oos_metrics["win_rate"]))
        st.metric("Profit Factor", _ratio(oos_metrics["profit_factor"]))
        st.metric("Num Trades",    str(oos_metrics["num_trades"]))

    with st.expander("Per-Fold Detail"):
        rows = []
        for f in folds:
            rows.append({
                "Fold": f.fold_num,
                "Train Window": f"{f.train_start.date()} → {f.train_end.date()}",
                "Test Window":  f"{f.test_start.date()} → {f.test_end.date()}",
                "RSI Period":   f.best_params.get("rsi_period"),
                "Entry Level":  f.best_params.get("rsi_entry_level"),
                "Exit Level":   f.best_params.get("rsi_exit_level"),
                "IS Sharpe":    f"{f.is_sharpe:.3f}",
                "OOS Sharpe":   f"{f.oos_metrics.get('sharpe', 0):.3f}",
                "OOS Return":   _pct(f.oos_metrics.get("total_return", 0.0)),
                "OOS Max DD":   _pct(f.oos_metrics.get("max_drawdown", 0.0)),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Fold"), use_container_width=True)

    # 5. Equity curves
    st.subheader("Equity Curves: Naïve In-Sample vs Walk-Forward OOS")
    fig_eq = go.Figure()
    for f in folds:
        fig_eq.add_vrect(
            x0=f.test_start, x1=f.test_end,
            fillcolor="rgba(255,140,0,0.08)", layer="below", line_width=0,
        )
    fig_eq.add_trace(go.Scatter(
        x=naive_equity.index, y=naive_equity.values,
        name="Naïve In-Sample (RSI 14 / level 50)",
        line=dict(color="#4C72B0", width=2),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>In-Sample</extra>",
    ))
    fig_eq.add_trace(go.Scatter(
        x=oos_equity.index, y=oos_equity.values,
        name="Walk-Forward OOS (stitched)",
        line=dict(color="#FF8C00", width=2.5),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>Walk-Forward OOS</extra>",
    ))
    for f in folds:
        fig_eq.add_vline(
            x=f.test_start.timestamp() * 1000,
            line=dict(color="rgba(100,100,100,0.25)", width=1, dash="dot"),
        )
    fig_eq.update_layout(
        title=f"Cumulative Equity — {rsi_ticker} · Naïve In-Sample vs Walk-Forward OOS",
        xaxis_title="Date", yaxis_title="Equity (1.0 = starting capital)",
        height=560, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(tickformat=".3f"),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(fig_eq, use_container_width=True)
    st.caption(
        "Orange shaded regions = blind-test (OOS) windows. "
        "Dotted lines = fold boundaries. "
        "Walk-forward curve is built strictly from data the optimiser never saw."
    )

# ===========================================================================
# EXPERIMENT 2 — Covered Call Buy-Write
# ===========================================================================
elif experiment == "Covered Call":
    st.title("Covered Call (Buy-Write) Backtester")
    st.caption(
        f"Ticker: **{cc_ticker}** · "
        f"Sell monthly calls at Δ={delta_target:.2f}, {dte}d DTE · "
        "Black-Scholes pricing via ^VIX · "
        "Compare vs Buy-and-Hold"
    )

    if not run_cc_btn:
        st.info("Configure parameters in the sidebar, then click **▶ Run Covered Call Backtest**.")
        st.stop()

    # 1. Load underlying + VIX
    with st.spinner(f"Fetching {cc_ticker} and ^VIX data from Schwab…"):
        try:
            prices = load_ticker(
                cc_ticker,
                start=cc_start.strftime("%Y-%m-%d"),
                end=cc_end.strftime("%Y-%m-%d"),
            )
            vix = load_ticker(
                "^VIX",
                start=cc_start.strftime("%Y-%m-%d"),
                end=cc_end.strftime("%Y-%m-%d"),
            )
        except Exception as exc:
            st.error(f"Data load failed: {exc}")
            st.stop()

    if prices.empty or vix.empty:
        st.error("No data returned. Check the ticker symbol and date range.")
        st.stop()

    st.success(
        f"Loaded **{len(prices):,} trading days** of {cc_ticker} "
        f"and ^VIX ({prices.index[0].date()} → {prices.index[-1].date()})"
    )

    # 2. Run backtest(s)
    INITIAL_SHARES = 200
    INITIAL_CASH   = 10_000.0

    with st.spinner("Running covered call simulation…"):
        try:
            cc_equity, bnh_equity, trades_df, cash_series = run_covered_call_backtest(
                prices=prices,
                vix=vix,
                delta_target=delta_target,
                dte=dte,
                fee=cc_fee / 100,
                slippage=cc_slip / 100,
                iv_filter=False,
                initial_shares=INITIAL_SHARES,
                initial_cash=INITIAL_CASH,
            )
            if iv_filter:
                iv_equity, _, iv_trades_df, iv_cash_series = run_covered_call_backtest(
                    prices=prices,
                    vix=vix,
                    delta_target=delta_target,
                    dte=dte,
                    fee=cc_fee / 100,
                    slippage=cc_slip / 100,
                    iv_filter=True,
                    iv_window=iv_window,
                    initial_shares=INITIAL_SHARES,
                    initial_cash=INITIAL_CASH,
                )
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    # 3. Metrics comparison
    st.subheader("Performance Comparison")
    with st.expander("How to read these numbers"):
        st.markdown(
            f"""
**Starting position:** {INITIAL_SHARES} shares + **${INITIAL_CASH:,.0f}** cash reserve.

**Buy & Hold** is the passive baseline — buy the underlying on day one and never trade.
Cash stays idle throughout.

**Covered Call** adds a monthly income layer. Each cycle works as follows:

| Event | Cash effect |
|---|---|
| Sell call (1st trading day of month) | **Cash increases** — premium × 100 shares (1 contract) received immediately |
| Expiry: call expires worthless | No change — premium already banked |
| Expiry: call is exercised | 100 shares delivered at **strike price** (cash in). Re-buy at **market close** only if cash is sufficient — if not, share count stays reduced and no further calls are written until shares ≥ 100 |

**IV-Timed Covered Call** (when enabled) only writes a call when VIX is above its rolling
mean — i.e., when implied volatility is picking up. Skipped months hold shares naked.
This concentrates premium collection into higher-IV environments where premiums are richer.

**What to look for:**
- **Cash remaining ↑** vs starting ${INITIAL_CASH:,.0f} → net premium income over the period.
- **Higher Sharpe or lower max drawdown** → premium income is smoothing the equity curve.
- **Lower total return** → the underlying ran past the strike repeatedly, capping gains.
- **IV-Timed: fewer cycles** → months were skipped when IV was low.
- **IV-Timed: cash remaining higher** → higher average premium per cycle collected.
            """
        )

    cc_metrics  = compute_metrics(cc_equity.pct_change().fillna(0),  cc_equity)
    bnh_metrics = compute_metrics(bnh_equity.pct_change().fillna(0), bnh_equity)

    if iv_filter:
        iv_metrics = compute_metrics(iv_equity.pct_change().fillna(0), iv_equity)
        col_bnh, col_cc, col_iv = st.columns(3)
    else:
        col_bnh, col_cc = st.columns(2)

    with col_bnh:
        st.markdown(f"#### 📈 Buy & Hold  *({cc_ticker})*")
        st.metric("Total Return",  _pct(bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(bnh_metrics["max_drawdown"]))

    with col_cc:
        st.markdown(f"#### 📋 Covered Call  *(Δ={delta_target:.2f}, {dte}d)*")
        st.metric("Total Return",  _pct(cc_metrics["total_return"]),
                  delta=_delta_pct(cc_metrics["total_return"], bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(cc_metrics["cagr"]),
                  delta=_delta_pct(cc_metrics["cagr"], bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(cc_metrics["sharpe"]),
                  delta=_delta_ratio(cc_metrics["sharpe"], bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(cc_metrics["max_drawdown"]),
                  delta=_delta_pct(cc_metrics["max_drawdown"], bnh_metrics["max_drawdown"]),
                  delta_color="inverse")
        st.metric("Start Cash", f"${INITIAL_CASH:,.2f}")
        st.metric("End Cash",   f"${cash_series.iloc[-1]:,.2f}",
                  delta=f"${cash_series.iloc[-1] - INITIAL_CASH:+,.2f}")

    if iv_filter:
        with col_iv:
            st.markdown(f"#### 🎯 IV-Timed CC  *(IV>{iv_window}d mean)*")
            st.metric("Total Return",  _pct(iv_metrics["total_return"]),
                      delta=_delta_pct(iv_metrics["total_return"], bnh_metrics["total_return"]))
            st.metric("CAGR",          _pct(iv_metrics["cagr"]),
                      delta=_delta_pct(iv_metrics["cagr"], bnh_metrics["cagr"]))
            st.metric("Sharpe Ratio",  _ratio(iv_metrics["sharpe"]),
                      delta=_delta_ratio(iv_metrics["sharpe"], bnh_metrics["sharpe"]))
            st.metric("Max Drawdown",  _pct(iv_metrics["max_drawdown"]),
                      delta=_delta_pct(iv_metrics["max_drawdown"], bnh_metrics["max_drawdown"]),
                      delta_color="inverse")
            st.metric("Start Cash", f"${INITIAL_CASH:,.2f}")
            st.metric("End Cash",   f"${iv_cash_series.iloc[-1]:,.2f}",
                      delta=f"${iv_cash_series.iloc[-1] - INITIAL_CASH:+,.2f}")

    # Option cycle summary metrics
    st.divider()
    if iv_filter:
        sum_col1, sum_col2 = st.columns(2)
        with sum_col1:
            st.markdown("**Standard CC Cycles**")
            if not trades_df.empty:
                n_exp = (trades_df["outcome"].str.startswith("expired")).sum()
                n_exc = (trades_df["outcome"].str.startswith("exercised")).sum()
                ca, cb, cc_ = st.columns(3)
                ca.metric("Total Cycles", len(trades_df))
                cb.metric("Expired", f"{n_exp} ({n_exp/len(trades_df)*100:.0f}%)")
                cc_.metric("Exercised", f"{n_exc} ({n_exc/len(trades_df)*100:.0f}%)")
        with sum_col2:
            st.markdown("**IV-Timed CC Cycles**")
            if not iv_trades_df.empty:
                n_exp_iv = (iv_trades_df["outcome"].str.startswith("expired")).sum()
                n_exc_iv = (iv_trades_df["outcome"].str.startswith("exercised")).sum()
                da, db, dc = st.columns(3)
                da.metric("Total Cycles", len(iv_trades_df))
                db.metric("Expired", f"{n_exp_iv} ({n_exp_iv/len(iv_trades_df)*100:.0f}%)")
                dc.metric("Exercised", f"{n_exc_iv} ({n_exc_iv/len(iv_trades_df)*100:.0f}%)")
                skipped = len(trades_df) - len(iv_trades_df)
                st.caption(f"↳ {skipped} month(s) skipped — IV was below {iv_window}d rolling mean")
    else:
        if not trades_df.empty:
            n_expired   = (trades_df["outcome"].str.startswith("expired")).sum()
            n_exercised = (trades_df["outcome"].str.startswith("exercised")).sum()
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Total Cycles", len(trades_df))
            col_b.metric("Expired Worthless", f"{n_expired} ({n_expired/len(trades_df)*100:.0f}%)")
            col_c.metric("Exercised", f"{n_exercised} ({n_exercised/len(trades_df)*100:.0f}%)")

    # 4. Equity curve
    st.subheader(f"Equity Curves — {cc_ticker}")
    fig_cc = go.Figure()

    # Shade exercised cycles (standard CC)
    if not trades_df.empty:
        for _, row in trades_df[trades_df["outcome"].str.startswith("exercised")].iterrows():
            fig_cc.add_vrect(
                x0=row["entry_date"], x1=row["expiry_date"],
                fillcolor="rgba(220,50,50,0.07)", layer="below", line_width=0,
            )

    fig_cc.add_trace(go.Scatter(
        x=bnh_equity.index, y=bnh_equity.values,
        name=f"Buy & Hold ({cc_ticker})",
        line=dict(color="#4C72B0", width=2),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>Buy & Hold</extra>",
    ))
    fig_cc.add_trace(go.Scatter(
        x=cc_equity.index, y=cc_equity.values,
        name=f"Covered Call (Δ={delta_target:.2f}, {dte}d)",
        line=dict(color="#FF8C00", width=2.5),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>Covered Call</extra>",
    ))
    if iv_filter:
        fig_cc.add_trace(go.Scatter(
            x=iv_equity.index, y=iv_equity.values,
            name=f"IV-Timed CC (IV>{iv_window}d mean)",
            line=dict(color="#2CA02C", width=2.5, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>IV-Timed CC</extra>",
        ))

    title_str = f"Covered Call vs Buy-and-Hold — {cc_ticker}  (Δ={delta_target:.2f}, {dte}d DTE)"
    if iv_filter:
        title_str += f"  |  IV-Timed (>{iv_window}d mean)"
    fig_cc.update_layout(
        title=title_str,
        xaxis_title="Date", yaxis_title="Equity (1.0 = starting capital)",
        height=520, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(tickformat=".3f"),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(fig_cc, use_container_width=True)
    st.caption(
        "Red shaded regions = months when the standard call was exercised (underlying capped). "
        "Green dashed line = IV-timed variant (only sells when VIX > rolling mean)."
        if iv_filter else
        "Red shaded regions = months when the call was exercised (underlying capped). "
        "Premium income is added at each cycle; upside is capped at the strike."
    )

    # 5. Trade log
    log_tabs = st.tabs(["Standard CC Log", "IV-Timed CC Log"]) if iv_filter else [None]

    def _render_trade_log(df: pd.DataFrame) -> None:
        if df.empty:
            st.warning("No completed option cycles in the selected date range.")
            return
        display_df = df.copy()
        display_df["premium_collected"] = display_df["premium_collected"].map("${:.4f}".format)
        display_df["premium_usd"]       = display_df["premium_usd"].map("${:,.2f}".format)
        display_df["cycle_pnl_usd"]     = display_df["cycle_pnl_usd"].map("${:+,.2f}".format)
        display_df["cycle_pnl_frac"]    = display_df["cycle_pnl_frac"].map("{:+.4f}".format)
        display_df.columns = [
            "Entry Date", "Expiry Date", "Underlying Entry", "Strike",
            "Premium/Share", "Premium Total", "Outcome",
            "Cycle P&L ($)", "Cycle P&L (%)",
        ]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    if iv_filter:
        with log_tabs[0]:
            st.subheader("Standard CC — Option Cycle Log")
            _render_trade_log(trades_df)
        with log_tabs[1]:
            st.subheader("IV-Timed CC — Option Cycle Log")
            _render_trade_log(iv_trades_df)
    else:
        st.subheader("Option Cycle Log")
        _render_trade_log(trades_df)

# ===========================================================================
# EXPERIMENT 3 — VIX Regime Switcher
# ===========================================================================
elif experiment == "VIX Regime":
    st.title("VIX Regime Switcher")
    st.caption(
        f"Ticker: **{vr_ticker}** · "
        f"Regimes: 100% (VIX<{vr_low}) / 50% ({vr_low}–{vr_high}) / 0% (VIX≥{vr_high}) · "
        "Walk-forward optimises VIX thresholds"
    )

    if not run_vr_btn:
        st.info("Configure parameters in the sidebar, then click **▶ Run VIX Regime Backtest**.")
        st.stop()

    # 1. Load data
    with st.spinner(f"Fetching {vr_ticker} and ^VIX from Schwab…"):
        try:
            prices = load_ticker(vr_ticker, start=vr_start.strftime("%Y-%m-%d"),
                                 end=vr_end.strftime("%Y-%m-%d"))
            vix    = load_ticker("^VIX",    start=vr_start.strftime("%Y-%m-%d"),
                                 end=vr_end.strftime("%Y-%m-%d"))
        except Exception as exc:
            st.error(f"Data load failed: {exc}")
            st.stop()

    st.success(
        f"Loaded **{len(prices):,} trading days** "
        f"({prices.index[0].date()} → {prices.index[-1].date()})"
    )

    # 2. Walk-forward with progress bar
    st.subheader("Walk-Forward Optimisation Progress")
    engine = VIXRegimeEngine(
        train_months=vr_train, test_months=vr_test,
        fee=vr_fee / 100, slippage=vr_slip / 100,
    )
    n_folds = engine.get_fold_count(prices)
    if n_folds == 0:
        st.error(f"Not enough data for any fold. Need ≥ {vr_train + vr_test} months.")
        st.stop()

    progress_bar = st.progress(0, text=f"Processing fold 0 / {n_folds}…")

    def _vr_on_progress(done: int, total: int) -> None:
        progress_bar.progress(done / total, text=f"Processing fold {done} / {total}…")

    folds, oos_equity, naive_equity = engine.run(prices, vix, progress_callback=_vr_on_progress)
    progress_bar.progress(1.0, text=f"Complete — {n_folds} fold(s) processed.")

    # 3. Regime timeline — dual-axis: price + VIX with coloured regime bands
    st.subheader("VIX Regime Timeline")

    # Use the median best thresholds from OOS folds to colour the full history
    median_low  = float(pd.Series([f.best_vix_low  for f in folds]).median())
    median_high = float(pd.Series([f.best_vix_high for f in folds]).median())
    regime_series = build_regime_series(prices, vix, median_low, median_high)

    _REGIME_COLOUR = {"Low": "rgba(50,180,80,0.15)", "Mid": "rgba(255,200,0,0.15)",
                      "High": "rgba(220,50,50,0.15)"}

    fig_timeline = go.Figure()

    # Shade regime bands as vrect blocks (group consecutive same-regime runs)
    prev_regime, band_start = regime_series.iloc[0], regime_series.index[0]
    for date, reg in regime_series.items():
        if reg != prev_regime:
            fig_timeline.add_vrect(
                x0=band_start, x1=date,
                fillcolor=_REGIME_COLOUR[prev_regime], layer="below", line_width=0,
            )
            prev_regime, band_start = reg, date
    fig_timeline.add_vrect(
        x0=band_start, x1=regime_series.index[-1],
        fillcolor=_REGIME_COLOUR[prev_regime], layer="below", line_width=0,
    )

    # Price line (primary y-axis)
    fig_timeline.add_trace(go.Scatter(
        x=prices.index, y=prices["close"],
        name=vr_ticker, line=dict(color="#4C72B0", width=1.5),
        hovertemplate="%{x|%Y-%m-%d}  %{y:,.0f}<extra>" + vr_ticker + "</extra>",
    ))

    # VIX line (secondary y-axis)
    vix_aligned = vix["close"].reindex(prices.index).ffill()
    fig_timeline.add_trace(go.Scatter(
        x=vix_aligned.index, y=vix_aligned.values,
        name="^VIX", line=dict(color="#888", width=1, dash="dot"),
        yaxis="y2",
        hovertemplate="%{x|%Y-%m-%d}  VIX %{y:.1f}<extra>^VIX</extra>",
    ))

    # Threshold lines on secondary axis
    fig_timeline.add_hline(y=median_low,  line=dict(color="green", width=1, dash="dash"), yref="y2")
    fig_timeline.add_hline(y=median_high, line=dict(color="red",   width=1, dash="dash"), yref="y2")

    fig_timeline.update_layout(
        title=f"VIX Regime Timeline — {vr_ticker} (thresholds: {median_low:.0f} / {median_high:.0f})",
        xaxis_title="Date",
        yaxis=dict(title=vr_ticker, tickformat=",.0f"),
        yaxis2=dict(title="VIX", overlaying="y", side="right", showgrid=False),
        height=420, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=60, t=60, b=20),
    )
    st.plotly_chart(fig_timeline, use_container_width=True)
    st.caption(
        "🟢 Green = Low VIX (100% long) · 🟡 Yellow = Mid VIX (50% long) · "
        "🔴 Red = High VIX (flat/cash). "
        f"Dashed lines = walk-forward median thresholds ({median_low:.0f} / {median_high:.0f})."
    )

    # 4. Regime occupancy chart
    st.subheader("Regime Occupancy")
    occupancy = regime_series.value_counts().reindex(["Low", "Mid", "High"]).fillna(0)
    occupancy_pct = (occupancy / occupancy.sum() * 100).round(1)

    fig_occ = go.Figure(go.Bar(
        x=["Low VIX\n(100% long)", "Mid VIX\n(50% long)", "High VIX\n(flat)"],
        y=occupancy_pct.values,
        marker_color=["#2ecc71", "#f39c12", "#e74c3c"],
        text=[f"{v:.1f}%" for v in occupancy_pct.values],
        textposition="outside",
    ))
    fig_occ.update_layout(
        title="% of Trading Days in Each Regime",
        yaxis_title="% of Days", yaxis=dict(range=[0, 100]),
        height=320, margin=dict(l=20, r=20, t=50, b=20),
        showlegend=False,
    )
    st.plotly_chart(fig_occ, use_container_width=True)

    # 5. Performance comparison
    st.subheader("Performance Comparison")
    with st.expander("How to read these numbers"):
        st.markdown(
            """
**Buy & Hold** is the passive baseline — 100% long the underlying at all times, no regime logic.

**Naïve Regime** applies the VIX thresholds you set in the sidebar to the *full* date range.
These thresholds were not optimised; they represent your prior belief about where regimes change.

**Walk-Forward OOS** is the honest number. Each fold trains on history to find the VIX
thresholds that maximised Sharpe, then applies those thresholds blindly to the next test window
it has never seen. The test segments are stitched together into one equity curve.

**What to look for:**
- If OOS Sharpe > Buy & Hold → the VIX regime signal has genuine predictive value.
- Large gap between Naïve and OOS → the sidebar thresholds were lucky for the full period
  but don't generalise fold-by-fold.
- Per-Fold Detail shows which VIX boundaries were chosen each period and whether IS Sharpe
  translated to OOS Sharpe (IS/OOS correlation = robustness check).
            """
        )
    bnh_equity, _   = run_vix_regime_backtest(prices, vix, vix_low=0, vix_high=999,
                                               fee=0, slippage=0)   # always 100% → pure B&H
    naive_metrics   = compute_metrics(naive_equity.pct_change().fillna(0), naive_equity)
    oos_metrics     = compute_metrics(oos_equity.pct_change().fillna(0),   oos_equity)
    bnh_metrics     = compute_metrics(bnh_equity.pct_change().fillna(0),   bnh_equity)

    col_bnh, col_naive, col_oos = st.columns(3)
    with col_bnh:
        st.markdown(f"#### 📈 Buy & Hold")
        st.metric("Total Return",  _pct(bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(bnh_metrics["max_drawdown"]))

    with col_naive:
        st.markdown(f"#### 📊 Naïve Regime  *(VIX {vr_low}/{vr_high})*")
        st.metric("Total Return",  _pct(naive_metrics["total_return"]),
                  delta=_delta_pct(naive_metrics["total_return"], bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(naive_metrics["cagr"]),
                  delta=_delta_pct(naive_metrics["cagr"], bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(naive_metrics["sharpe"]),
                  delta=_delta_ratio(naive_metrics["sharpe"], bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(naive_metrics["max_drawdown"]),
                  delta=_delta_pct(naive_metrics["max_drawdown"], bnh_metrics["max_drawdown"]),
                  delta_color="inverse")

    with col_oos:
        st.markdown("#### 🔒 Walk-Forward OOS")
        st.metric("Total Return",  _pct(oos_metrics["total_return"]),
                  delta=_delta_pct(oos_metrics["total_return"], bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(oos_metrics["cagr"]),
                  delta=_delta_pct(oos_metrics["cagr"], bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(oos_metrics["sharpe"]),
                  delta=_delta_ratio(oos_metrics["sharpe"], bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(oos_metrics["max_drawdown"]),
                  delta=_delta_pct(oos_metrics["max_drawdown"], bnh_metrics["max_drawdown"]),
                  delta_color="inverse")

    with st.expander("Per-Fold Detail"):
        rows = []
        for f in folds:
            rows.append({
                "Fold": f.fold_num,
                "Train": f"{f.train_start.date()} → {f.train_end.date()}",
                "Test":  f"{f.test_start.date()} → {f.test_end.date()}",
                "Best VIX Low":  f.best_vix_low,
                "Best VIX High": f.best_vix_high,
                "IS Sharpe":     f"{f.is_sharpe:.3f}",
                "OOS Sharpe":    f"{f.oos_metrics.get('sharpe', 0):.3f}",
                "OOS Return":    _pct(f.oos_metrics.get("total_return", 0.0)),
                "OOS Max DD":    _pct(f.oos_metrics.get("max_drawdown", 0.0)),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Fold"), use_container_width=True)

    # 6. Equity curves — three-way comparison
    st.subheader("Equity Curves: Buy & Hold vs Naïve Regime vs Walk-Forward OOS")
    fig_eq = go.Figure()

    for f in folds:
        fig_eq.add_vrect(
            x0=f.test_start, x1=f.test_end,
            fillcolor="rgba(255,140,0,0.07)", layer="below", line_width=0,
        )

    fig_eq.add_trace(go.Scatter(
        x=bnh_equity.index, y=bnh_equity.values,
        name=f"Buy & Hold ({vr_ticker})",
        line=dict(color="#555", width=1.5, dash="dot"),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>B&H</extra>",
    ))
    fig_eq.add_trace(go.Scatter(
        x=naive_equity.index, y=naive_equity.values,
        name=f"Naïve Regime (VIX {vr_low}/{vr_high})",
        line=dict(color="#4C72B0", width=2),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>Naïve</extra>",
    ))
    fig_eq.add_trace(go.Scatter(
        x=oos_equity.index, y=oos_equity.values,
        name="Walk-Forward OOS (stitched)",
        line=dict(color="#FF8C00", width=2.5),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>WF OOS</extra>",
    ))
    for f in folds:
        fig_eq.add_vline(
            x=f.test_start.timestamp() * 1000,
            line=dict(color="rgba(100,100,100,0.2)", width=1, dash="dot"),
        )
    fig_eq.update_layout(
        title=f"Equity Curves — {vr_ticker} · VIX Regime Strategy",
        xaxis_title="Date", yaxis_title="Equity (1.0 = starting capital)",
        height=520, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(tickformat=".3f"),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(fig_eq, use_container_width=True)
    st.caption(
        "Orange shaded regions = OOS blind-test windows. "
        "Walk-forward curve uses VIX thresholds trained on prior data only."
    )

# ===========================================================================
# EXPERIMENT 4 — Iron Condor Simulator
# ===========================================================================
elif experiment == "Iron Condor":
    st.title("Iron Condor Simulator")
    st.caption(
        f"Ticker: **{ic_ticker}** · "
        f"Short call Δ={ic_call_delta:.2f} / Short put |Δ|={ic_put_delta:.2f} · "
        f"Wings ±{ic_wing_width:.0f}pts · {ic_dte}d DTE · "
        "Black-Scholes pricing via ^VIX · Walk-forward optimised"
    )

    if not run_ic_btn:
        st.info("Configure parameters in the sidebar, then click **▶ Run Iron Condor Backtest**.")
        st.stop()

    # 1. Load data
    with st.spinner(f"Fetching {ic_ticker} and ^VIX data from Schwab…"):
        try:
            prices = load_ticker(
                ic_ticker,
                start=ic_start.strftime("%Y-%m-%d"),
                end=ic_end.strftime("%Y-%m-%d"),
            )
            vix = load_ticker(
                "^VIX",
                start=ic_start.strftime("%Y-%m-%d"),
                end=ic_end.strftime("%Y-%m-%d"),
            )
        except Exception as exc:
            st.error(f"Data load failed: {exc}")
            st.stop()

    if prices.empty or vix.empty:
        st.error("No data returned. Check the ticker symbol and date range.")
        st.stop()

    st.success(
        f"Loaded **{len(prices):,} trading days** of {ic_ticker} "
        f"and ^VIX ({prices.index[0].date()} → {prices.index[-1].date()})"
    )

    # 2. Walk-forward with progress bar
    st.subheader("Walk-Forward Optimisation Progress")
    engine = IronCondorEngine(
        train_months=ic_train, test_months=ic_test,
        fee=ic_fee / 100, slippage=ic_slip / 100,
        wing_width=ic_wing_width, dte=ic_dte,
    )
    n_folds = engine.get_fold_count(prices)
    if n_folds == 0:
        st.error(f"Not enough data for any fold. Need ≥ {ic_train + ic_test} months.")
        st.stop()

    progress_bar = st.progress(0, text=f"Processing fold 0 / {n_folds}…")

    def _ic_on_progress(done: int, total: int) -> None:
        progress_bar.progress(done / total, text=f"Processing fold {done} / {total}…")

    folds, oos_equity, naive_equity = engine.run(prices, vix, progress_callback=_ic_on_progress)
    progress_bar.progress(1.0, text=f"Complete — {n_folds} fold(s) processed.")

    # Also run a single-pass full-period backtest with user's sidebar params for trade log / charts
    with st.spinner("Running single-pass Iron Condor backtest with current parameters…"):
        ic_equity, bnh_equity, trades_df = run_iron_condor_backtest(
            prices=prices,
            vix=vix,
            call_delta_target=ic_call_delta,
            put_delta_target=ic_put_delta,
            wing_width=ic_wing_width,
            profit_target=ic_profit_target,
            loss_limit=ic_loss_limit,
            dte=ic_dte,
            fee=ic_fee / 100,
            slippage=ic_slip / 100,
        )

    # 3. Performance comparison — 3 columns
    st.subheader("Performance Comparison")
    with st.expander("How to read these numbers"):
        st.markdown(
            """
**Buy & Hold** is the passive baseline — long the underlying with no options overlay.

**Single-Pass IC** runs a full-period iron condor backtest using the exact delta and exit
parameters you set in the sidebar. Because those parameters were chosen by you (or by intuition)
rather than being validated on held-out data, this result may be optimistic.

**Walk-Forward OOS** is the honest number. Each fold grid-searches call/put deltas and exit
rules on the training window, then applies the winning combination blindly to the next test
window. The test segments are stitched into one curve.

**What to look for:**
- Iron Condor is a premium-selling strategy: expect *lower max drawdown and smoother equity*
  rather than higher total return vs Buy & Hold.
- If OOS Sharpe ≈ Single-Pass Sharpe → delta and exit choices are robust across regimes.
- A high stop-loss exit % in the cycle breakdown means the wings were too narrow or the
  loss limit too tight — consider widening.
            """
        )
    ic_metrics    = compute_metrics(ic_equity.pct_change().fillna(0),    ic_equity)
    oos_metrics   = compute_metrics(oos_equity.pct_change().fillna(0),   oos_equity)
    bnh_metrics   = compute_metrics(bnh_equity.pct_change().fillna(0),   bnh_equity)
    naive_metrics = compute_metrics(naive_equity.pct_change().fillna(0), naive_equity)

    col_bnh, col_naive, col_oos = st.columns(3)
    with col_bnh:
        st.markdown(f"#### 📈 Buy & Hold  *({ic_ticker})*")
        st.metric("Total Return",  _pct(bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(bnh_metrics["max_drawdown"]))

    with col_naive:
        st.markdown(f"#### 📊 Single-Pass IC  *(Δ {ic_call_delta:.2f}/{ic_put_delta:.2f})*")
        st.metric("Total Return",  _pct(ic_metrics["total_return"]),
                  delta=_delta_pct(ic_metrics["total_return"], bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(ic_metrics["cagr"]),
                  delta=_delta_pct(ic_metrics["cagr"], bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(ic_metrics["sharpe"]),
                  delta=_delta_ratio(ic_metrics["sharpe"], bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(ic_metrics["max_drawdown"]),
                  delta=_delta_pct(ic_metrics["max_drawdown"], bnh_metrics["max_drawdown"]),
                  delta_color="inverse")

    with col_oos:
        st.markdown("#### 🔒 Walk-Forward OOS  *(stitched blind-test folds)*")
        st.metric("Total Return",  _pct(oos_metrics["total_return"]),
                  delta=_delta_pct(oos_metrics["total_return"], bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(oos_metrics["cagr"]),
                  delta=_delta_pct(oos_metrics["cagr"], bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(oos_metrics["sharpe"]),
                  delta=_delta_ratio(oos_metrics["sharpe"], bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(oos_metrics["max_drawdown"]),
                  delta=_delta_pct(oos_metrics["max_drawdown"], bnh_metrics["max_drawdown"]),
                  delta_color="inverse")

    # Cycle-level stats
    if not trades_df.empty:
        n_profit = (trades_df["exit_reason"] == "profit_target").sum()
        n_loss   = (trades_df["exit_reason"] == "loss_limit").sum()
        n_expiry = trades_df["exit_reason"].str.startswith("expiry").sum()
        win_cycles = (trades_df["net_pnl_frac"] > 0).sum()
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("Total Cycles", len(trades_df))
        col_b.metric("Profit Target Exits", f"{n_profit} ({n_profit/len(trades_df)*100:.0f}%)")
        col_c.metric("Stop-Loss Exits",      f"{n_loss}   ({n_loss/len(trades_df)*100:.0f}%)")
        col_d.metric("Held to Expiry",        f"{n_expiry} ({n_expiry/len(trades_df)*100:.0f}%)")

    # 4. P&L distribution histogram
    if not trades_df.empty:
        st.subheader("Cycle P&L Distribution")
        fig_hist = go.Figure(go.Histogram(
            x=trades_df["net_pnl_frac"] * 100,
            nbinsx=20,
            marker_color="#4C72B0",
            opacity=0.8,
            name="P&L per cycle (%)",
        ))
        fig_hist.add_vline(
            x=0, line=dict(color="red", width=1.5, dash="dash"),
        )
        fig_hist.update_layout(
            title="Iron Condor Cycle P&L Distribution (% of underlying at entry)",
            xaxis_title="Net P&L (% of entry price)", yaxis_title="# Cycles",
            height=340, margin=dict(l=20, r=20, t=50, b=20),
            showlegend=False,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # 5. Exit type breakdown bar chart
    if not trades_df.empty:
        st.subheader("Exit Type Breakdown")
        exit_counts = trades_df["exit_reason"].value_counts()
        fig_exits = go.Figure(go.Bar(
            x=exit_counts.index.tolist(),
            y=exit_counts.values,
            marker_color=["#2ecc71" if "profit" in r else "#e74c3c" if "loss" in r else "#95a5a6"
                          for r in exit_counts.index],
            text=exit_counts.values,
            textposition="outside",
        ))
        fig_exits.update_layout(
            title="Number of Cycles by Exit Reason",
            yaxis_title="# Cycles",
            height=320, margin=dict(l=20, r=20, t=50, b=20),
            showlegend=False,
        )
        st.plotly_chart(fig_exits, use_container_width=True)

    # 6. Per-fold detail
    with st.expander("Per-Fold Walk-Forward Detail"):
        rows = []
        for f in folds:
            rows.append({
                "Fold": f.fold_num,
                "Train": f"{f.train_start.date()} → {f.train_end.date()}",
                "Test":  f"{f.test_start.date()} → {f.test_end.date()}",
                "Call Δ": f.best_params.get("call_delta_target"),
                "Put |Δ|": f.best_params.get("put_delta_target"),
                "Prof. Target": f.best_params.get("profit_target"),
                "Loss Limit": f.best_params.get("loss_limit"),
                "IS Sharpe":  f"{f.is_sharpe:.3f}",
                "OOS Sharpe": f"{f.oos_metrics.get('sharpe', 0):.3f}",
                "OOS Return": _pct(f.oos_metrics.get("total_return", 0.0)),
                "OOS Max DD": _pct(f.oos_metrics.get("max_drawdown", 0.0)),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Fold"), use_container_width=True)

    # 7. Equity curves — three-way comparison
    st.subheader(f"Equity Curves — {ic_ticker}")
    fig_eq = go.Figure()

    for f in folds:
        fig_eq.add_vrect(
            x0=f.test_start, x1=f.test_end,
            fillcolor="rgba(255,140,0,0.07)", layer="below", line_width=0,
        )

    fig_eq.add_trace(go.Scatter(
        x=bnh_equity.index, y=bnh_equity.values,
        name=f"Buy & Hold ({ic_ticker})",
        line=dict(color="#555", width=1.5, dash="dot"),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>B&H</extra>",
    ))
    fig_eq.add_trace(go.Scatter(
        x=ic_equity.index, y=ic_equity.values,
        name=f"Single-Pass IC (Δ {ic_call_delta:.2f}/{ic_put_delta:.2f})",
        line=dict(color="#4C72B0", width=2),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>Single-Pass IC</extra>",
    ))
    fig_eq.add_trace(go.Scatter(
        x=oos_equity.index, y=oos_equity.values,
        name="Walk-Forward OOS (stitched)",
        line=dict(color="#FF8C00", width=2.5),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>WF OOS</extra>",
    ))
    for f in folds:
        fig_eq.add_vline(
            x=f.test_start.timestamp() * 1000,
            line=dict(color="rgba(100,100,100,0.2)", width=1, dash="dot"),
        )
    fig_eq.update_layout(
        title=f"Iron Condor vs Buy & Hold — {ic_ticker}",
        xaxis_title="Date", yaxis_title="Equity (1.0 = starting capital)",
        height=520, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(tickformat=".3f"),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(fig_eq, use_container_width=True)
    st.caption(
        "Orange shaded regions = OOS blind-test windows. "
        "IC equity reflects premium collected ± option P&L; no directional underlying exposure."
    )

    # 8. Trade log
    st.subheader("Iron Condor Trade Log")
    if trades_df.empty:
        st.warning("No completed iron condor cycles in the selected date range.")
    else:
        display_df = trades_df.copy()
        display_df["credit_received"] = display_df["credit_received"].map("{:.4f}".format)
        display_df["net_pnl_frac"]    = display_df["net_pnl_frac"].map("{:+.4f}".format)
        display_df.columns = [
            "Entry", "Exit", "Underlying",
            "Short Call K", "Short Put K",
            "Long Call K", "Long Put K",
            "Credit", "Exit Reason", "Net P&L (frac)",
        ]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

# ===========================================================================
# EXPERIMENT 5 — CBOE SKEW Contrarian
# ===========================================================================
elif experiment == "SKEW Contrarian":
    st.title("CBOE SKEW Contrarian")
    st.caption(
        f"Ticker: **{sk_ticker}** · "
        "Signal: CBOE SKEW Index Z-score · "
        f"Entry Z ≥ {sk_z_entry:.2f} → 100% long · "
        f"Exit Z ≤ {sk_z_exit:.2f} → flat · "
        "Walk-forward optimised"
    )
    st.info(
        "**How it works:** The CBOE SKEW Index measures the implied-vol premium of OTM puts "
        "vs ATM options. A spike in SKEW means the market is paying heavily for crash protection — "
        "historically a *contrarian bullish* signal. This strategy goes long when SKEW's "
        "rolling Z-score spikes above the entry threshold and exits to cash when it normalises.",
        icon="ℹ️",
    )

    if not run_sk_btn:
        st.info("Configure parameters in the sidebar, then click **▶ Run SKEW Contrarian Backtest**.")
        st.stop()

    # Validate thresholds
    if sk_z_exit >= sk_z_entry:
        st.error("Exit Z-score threshold must be strictly below the entry threshold.")
        st.stop()

    # 1. Load data
    with st.spinner(f"Fetching {sk_ticker} and ^SKEW data from Schwab…"):
        try:
            prices = load_ticker(
                sk_ticker,
                start=sk_start.strftime("%Y-%m-%d"),
                end=sk_end.strftime("%Y-%m-%d"),
            )
            skew_df = load_ticker(
                "^SKEW",
                start=sk_start.strftime("%Y-%m-%d"),
                end=sk_end.strftime("%Y-%m-%d"),
            )
        except Exception as exc:
            st.error(f"Data load failed: {exc}")
            st.stop()

    if prices.empty or skew_df.empty:
        st.error("No data returned. Check the ticker symbol and date range.")
        st.stop()

    st.success(
        f"Loaded **{len(prices):,} trading days** of {sk_ticker} "
        f"and ^SKEW ({prices.index[0].date()} → {prices.index[-1].date()})"
    )

    # 2. Walk-forward with progress bar
    st.subheader("Walk-Forward Optimisation Progress")
    engine = SKEWContrarianEngine(
        train_months=sk_train, test_months=sk_test,
        fee=sk_fee / 100, slippage=sk_slip / 100,
    )
    n_folds = engine.get_fold_count(prices)
    if n_folds == 0:
        st.error(f"Not enough data for any fold. Need ≥ {sk_train + sk_test} months.")
        st.stop()

    progress_bar = st.progress(0, text=f"Processing fold 0 / {n_folds}…")

    def _sk_on_progress(done: int, total: int) -> None:
        progress_bar.progress(done / total, text=f"Processing fold {done} / {total}…")

    folds, oos_equity, naive_equity = engine.run(prices, skew_df, progress_callback=_sk_on_progress)
    progress_bar.progress(1.0, text=f"Complete — {n_folds} fold(s) processed.")

    # Single-pass with user's sidebar params (for signal chart and metrics)
    single_equity, single_returns = run_skew_contrarian_backtest(
        prices=prices,
        skew=skew_df,
        skew_window=sk_window,
        z_entry=sk_z_entry,
        z_exit=sk_z_exit,
        fee=sk_fee / 100,
        slippage=sk_slip / 100,
    )
    z_score, skew_aligned, position_series = build_zscore_series(
        skew_df, prices.index, sk_window, sk_z_entry, sk_z_exit
    )

    # 3. Signal timeline — dual-axis: price + SKEW Z-score with threshold bands
    st.subheader("SKEW Signal Timeline")

    # Mark transitions: entry and exit dates
    pos_diff = position_series.diff().fillna(0)
    entry_dates = position_series.index[pos_diff > 0]
    exit_dates  = position_series.index[pos_diff < 0]

    fig_signal = go.Figure()

    # Shade long-exposure periods
    in_long = False
    long_start = None
    for date, pos in position_series.items():
        if pos == 1.0 and not in_long:
            in_long = True
            long_start = date
        elif pos == 0.0 and in_long:
            fig_signal.add_vrect(
                x0=long_start, x1=date,
                fillcolor="rgba(50,180,80,0.12)", layer="below", line_width=0,
            )
            in_long = False
    if in_long and long_start is not None:
        fig_signal.add_vrect(
            x0=long_start, x1=position_series.index[-1],
            fillcolor="rgba(50,180,80,0.12)", layer="below", line_width=0,
        )

    # SPX price (primary axis)
    fig_signal.add_trace(go.Scatter(
        x=prices.index, y=prices["close"],
        name=sk_ticker, line=dict(color="#4C72B0", width=1.5),
        hovertemplate="%{x|%Y-%m-%d}  %{y:,.0f}<extra>" + sk_ticker + "</extra>",
    ))

    # SKEW Z-score (secondary axis)
    fig_signal.add_trace(go.Scatter(
        x=z_score.index, y=z_score.values,
        name="SKEW Z-score", line=dict(color="#888", width=1, dash="dot"),
        yaxis="y2",
        hovertemplate="%{x|%Y-%m-%d}  Z=%{y:.2f}<extra>SKEW Z-score</extra>",
    ))

    # Threshold lines on secondary axis
    fig_signal.add_hline(y=sk_z_entry, line=dict(color="green", width=1.5, dash="dash"), yref="y2",
                         annotation_text=f"Entry Z={sk_z_entry}", annotation_position="right")
    fig_signal.add_hline(y=sk_z_exit,  line=dict(color="red",   width=1.5, dash="dash"), yref="y2",
                         annotation_text=f"Exit Z={sk_z_exit}",  annotation_position="right")

    # Entry/exit markers on price axis
    if len(entry_dates):
        fig_signal.add_trace(go.Scatter(
            x=entry_dates,
            y=prices["close"].reindex(entry_dates),
            mode="markers",
            name="Long Entry",
            marker=dict(symbol="triangle-up", size=10, color="green"),
            hovertemplate="%{x|%Y-%m-%d}  Entry<extra></extra>",
        ))
    if len(exit_dates):
        fig_signal.add_trace(go.Scatter(
            x=exit_dates,
            y=prices["close"].reindex(exit_dates),
            mode="markers",
            name="Exit (Flat)",
            marker=dict(symbol="triangle-down", size=10, color="red"),
            hovertemplate="%{x|%Y-%m-%d}  Exit<extra></extra>",
        ))

    fig_signal.update_layout(
        title=f"SKEW Contrarian Signal Timeline — {sk_ticker}",
        xaxis_title="Date",
        yaxis=dict(title=sk_ticker, tickformat=",.0f"),
        yaxis2=dict(title="SKEW Z-score", overlaying="y", side="right",
                    showgrid=False, zeroline=True, zerolinecolor="#ddd"),
        height=440, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=80, t=60, b=20),
    )
    st.plotly_chart(fig_signal, use_container_width=True)
    st.caption(
        "🟢 Green shading = periods when strategy is 100% long (Z-score above entry threshold). "
        "▲ green triangles = long entries · ▼ red triangles = exits to flat."
    )

    # 4. SKEW Z-score vs subsequent 20-day SPX return scatter
    st.subheader("SKEW Z-score vs Subsequent 20-day SPX Return")
    fwd_return_20 = prices["close"].pct_change(20).shift(-20)
    scatter_df = pd.DataFrame({
        "z_score": z_score,
        "fwd_20d_return": fwd_return_20,
    }).dropna()

    # Bin into deciles for trend clarity
    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=scatter_df["z_score"],
        y=scatter_df["fwd_20d_return"] * 100,
        mode="markers",
        marker=dict(
            color=scatter_df["z_score"],
            colorscale="RdYlGn",
            size=4,
            opacity=0.5,
            colorbar=dict(title="Z-score"),
        ),
        hovertemplate="Z=%{x:.2f}  Fwd 20d=%{y:.2f}%<extra></extra>",
        name="Daily observations",
    ))

    # Regression line
    valid = scatter_df.dropna()
    if len(valid) > 10:
        m, b = float("nan"), float("nan")
        try:
            coeffs = pd.Series(valid["fwd_20d_return"].values).to_frame()
            import numpy as _np
            m, b = _np.polyfit(valid["z_score"], valid["fwd_20d_return"] * 100, 1)
            x_line = pd.Series([valid["z_score"].min(), valid["z_score"].max()])
            fig_scatter.add_trace(go.Scatter(
                x=x_line, y=m * x_line + b,
                mode="lines",
                line=dict(color="navy", width=2),
                name=f"Trend (slope={m:.2f}%/σ)",
            ))
        except Exception:
            pass

    fig_scatter.add_vline(x=sk_z_entry, line=dict(color="green", width=1, dash="dash"))
    fig_scatter.add_vline(x=sk_z_exit,  line=dict(color="red",   width=1, dash="dash"))
    fig_scatter.add_hline(y=0, line=dict(color="gray", width=1))

    fig_scatter.update_layout(
        title=f"SKEW Z-score vs Forward 20-Day {sk_ticker} Return",
        xaxis_title="SKEW Z-score (rolling window)",
        yaxis_title="Subsequent 20-day SPX return (%)",
        height=400, hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.caption(
        "Each dot = one trading day. Positive slope confirms contrarian signal: "
        "high SKEW Z-score (extreme fear) predicts better forward returns. "
        "Green/red dashed lines = current entry/exit thresholds."
    )

    # 5. Performance comparison — 3 columns
    st.subheader("Performance Comparison")
    with st.expander("How to read these numbers"):
        st.markdown(
            """
**Buy & Hold** is the passive baseline — long the underlying at all times, no SKEW signal.

**Single-Pass** runs the full period with the exact Z-score window and thresholds you set in
the sidebar. Because those values were chosen after looking at the full price history, the result
may reflect curve-fitting rather than a real edge.

**Walk-Forward OOS** is the honest number. Each fold optimises the Z-score window and entry/exit
thresholds on the training window only, then applies them blindly to the next test window it has
never seen. The test segments are stitched into one continuous equity curve.

**What to look for:**
- The scatter chart above is the key evidence: a *positive slope* (high SKEW Z → positive
  forward returns) confirms the contrarian hypothesis in the raw data.
- If OOS Sharpe > Buy & Hold and close to Single-Pass → the SKEW signal is genuinely
  predictive, not just fitted.
- Low "% Days Long" means the strategy is highly selective — fewer trades, but each with
  stronger signal conviction.
            """
        )
    single_metrics = compute_metrics(single_returns, single_equity)
    oos_metrics    = compute_metrics(oos_equity.pct_change().fillna(0), oos_equity)
    naive_metrics  = compute_metrics(naive_equity.pct_change().fillna(0), naive_equity)
    bnh_equity     = prices["close"] / prices["close"].iloc[0]
    bnh_equity.name = "bnh_equity"
    bnh_metrics    = compute_metrics(bnh_equity.pct_change().fillna(0), bnh_equity)

    col_bnh, col_naive, col_oos = st.columns(3)
    with col_bnh:
        st.markdown(f"#### 📈 Buy & Hold  *({sk_ticker})*")
        st.metric("Total Return",  _pct(bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(bnh_metrics["max_drawdown"]))

    with col_naive:
        st.markdown(f"#### 📊 Single-Pass  *(Z {sk_z_entry:.1f}/{sk_z_exit:.1f}, w={sk_window}d)*")
        st.metric("Total Return",  _pct(single_metrics["total_return"]),
                  delta=_delta_pct(single_metrics["total_return"], bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(single_metrics["cagr"]),
                  delta=_delta_pct(single_metrics["cagr"], bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(single_metrics["sharpe"]),
                  delta=_delta_ratio(single_metrics["sharpe"], bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(single_metrics["max_drawdown"]),
                  delta=_delta_pct(single_metrics["max_drawdown"], bnh_metrics["max_drawdown"]),
                  delta_color="inverse")

    with col_oos:
        st.markdown("#### 🔒 Walk-Forward OOS  *(stitched blind-test folds)*")
        st.metric("Total Return",  _pct(oos_metrics["total_return"]),
                  delta=_delta_pct(oos_metrics["total_return"], bnh_metrics["total_return"]))
        st.metric("CAGR",          _pct(oos_metrics["cagr"]),
                  delta=_delta_pct(oos_metrics["cagr"], bnh_metrics["cagr"]))
        st.metric("Sharpe Ratio",  _ratio(oos_metrics["sharpe"]),
                  delta=_delta_ratio(oos_metrics["sharpe"], bnh_metrics["sharpe"]))
        st.metric("Max Drawdown",  _pct(oos_metrics["max_drawdown"]),
                  delta=_delta_pct(oos_metrics["max_drawdown"], bnh_metrics["max_drawdown"]),
                  delta_color="inverse")

    # Signal activity summary
    n_entries = int((position_series.diff().fillna(0) > 0).sum())
    pct_long  = (position_series == 1.0).mean()
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Entries", n_entries)
    col_b.metric("% Days Long", f"{pct_long * 100:.1f}%")
    col_c.metric("% Days Flat", f"{(1 - pct_long) * 100:.1f}%")

    # 6. Per-fold detail
    with st.expander("Per-Fold Walk-Forward Detail"):
        rows = []
        for f in folds:
            rows.append({
                "Fold": f.fold_num,
                "Train": f"{f.train_start.date()} → {f.train_end.date()}",
                "Test":  f"{f.test_start.date()} → {f.test_end.date()}",
                "Window": f.best_skew_window,
                "Z Entry": f.best_z_entry,
                "Z Exit":  f.best_z_exit,
                "IS Sharpe":  f"{f.is_sharpe:.3f}",
                "OOS Sharpe": f"{f.oos_metrics.get('sharpe', 0):.3f}",
                "OOS Return": _pct(f.oos_metrics.get("total_return", 0.0)),
                "OOS Max DD": _pct(f.oos_metrics.get("max_drawdown", 0.0)),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Fold"), use_container_width=True)

    # 7. Equity curves — three-way
    st.subheader(f"Equity Curves — {sk_ticker}")
    fig_eq = go.Figure()

    for f in folds:
        fig_eq.add_vrect(
            x0=f.test_start, x1=f.test_end,
            fillcolor="rgba(255,140,0,0.07)", layer="below", line_width=0,
        )

    fig_eq.add_trace(go.Scatter(
        x=bnh_equity.index, y=bnh_equity.values,
        name=f"Buy & Hold ({sk_ticker})",
        line=dict(color="#555", width=1.5, dash="dot"),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>B&H</extra>",
    ))
    fig_eq.add_trace(go.Scatter(
        x=single_equity.index, y=single_equity.values,
        name=f"Single-Pass (Z {sk_z_entry:.1f}/{sk_z_exit:.1f}, w={sk_window}d)",
        line=dict(color="#4C72B0", width=2),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>Single-Pass</extra>",
    ))
    fig_eq.add_trace(go.Scatter(
        x=oos_equity.index, y=oos_equity.values,
        name="Walk-Forward OOS (stitched)",
        line=dict(color="#FF8C00", width=2.5),
        hovertemplate="%{x|%Y-%m-%d}  %{y:.4f}<extra>WF OOS</extra>",
    ))
    for f in folds:
        fig_eq.add_vline(
            x=f.test_start.timestamp() * 1000,
            line=dict(color="rgba(100,100,100,0.2)", width=1, dash="dot"),
        )
    fig_eq.update_layout(
        title=f"SKEW Contrarian vs Buy & Hold — {sk_ticker}",
        xaxis_title="Date", yaxis_title="Equity (1.0 = starting capital)",
        height=520, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(tickformat=".3f"),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(fig_eq, use_container_width=True)
    st.caption(
        "Orange shaded regions = OOS blind-test windows. "
        "Walk-forward curve uses Z-score parameters trained on prior data only."
    )

# ===========================================================================
# EXPERIMENT 6 — Strategy Discovery
# ===========================================================================
if experiment == "Strategy Discovery":
    st.title("Strategy Discovery")
    st.caption(
        "Bayesian search (Optuna TPE) over indicator combinations and parameters. "
        "Fast train/test split evaluation — use Walk-Forward on top strategies for robust validation."
    )

    if not run_disc_btn and not load_disc_btn:
        st.info(
            "Configure the search in the sidebar, then click **▶ Run Discovery** "
            "to start a new search or **📂 Load Previous Results** to view a saved study."
        )
        st.stop()

    # -------------------------------------------------------------------
    # 1. Load market data
    # -------------------------------------------------------------------
    with st.spinner(f"Fetching {disc_ticker} data…"):
        try:
            prices = load_ticker(
                disc_ticker,
                start=disc_start.strftime("%Y-%m-%d"),
                end=disc_end.strftime("%Y-%m-%d"),
            )
        except Exception as exc:
            st.error(f"Failed to load {disc_ticker}: {exc}")
            st.stop()

    vix_data = None
    skew_data = None

    needs_vix  = disc_strategy_type in ("VIX Regime",) or (
        disc_strategy_type == "Equity Long-Only"
    )
    needs_skew = disc_strategy_type == "SKEW Contrarian"

    if needs_vix:
        with st.spinner("Fetching ^VIX…"):
            try:
                vix_data = load_ticker(
                    "^VIX",
                    start=disc_start.strftime("%Y-%m-%d"),
                    end=disc_end.strftime("%Y-%m-%d"),
                )
            except Exception as exc:
                st.warning(f"Could not load VIX: {exc}. VIX_THRESHOLD regime filter will be skipped.")

    if needs_skew:
        with st.spinner("Fetching ^SKEW…"):
            try:
                skew_data = load_ticker(
                    "^SKEW",
                    start=disc_start.strftime("%Y-%m-%d"),
                    end=disc_end.strftime("%Y-%m-%d"),
                )
            except Exception as exc:
                st.error(f"Could not load SKEW data: {exc}")
                st.stop()

    st.success(
        f"Loaded **{len(prices):,} trading days** "
        f"({prices.index[0].date()} → {prices.index[-1].date()})"
    )

    # -------------------------------------------------------------------
    # 2. Map UI strategy type → internal type string
    # -------------------------------------------------------------------
    _type_map = {
        "Equity Long-Only": "equity",
        "VIX Regime": "vix",
        "SKEW Contrarian": "skew",
    }
    strategy_type_key = _type_map[disc_strategy_type]

    allowed_inds = disc_indicators if disc_strategy_type == "Equity Long-Only" else None

    runner = DiscoveryRunner(study_name=disc_study_name)

    # -------------------------------------------------------------------
    # 3. Load only (no new trials)
    # -------------------------------------------------------------------
    if load_disc_btn and not run_disc_btn:
        study = runner.load_existing()
        if study is None:
            st.error(f"No saved study found for name **{disc_study_name}**.")
            st.stop()
        n_done = runner.n_completed()
        st.info(f"Loaded study **{disc_study_name}** — {n_done} completed trials.")

    # -------------------------------------------------------------------
    # 4. Run search
    # -------------------------------------------------------------------
    if run_disc_btn:
        objective_fn = make_objective(
            strategy_type=strategy_type_key,
            prices=prices,
            vix=vix_data,
            skew=skew_data,
            train_ratio=disc_train_pct / 100,
            target_metric=disc_target,
            fee=disc_fee / 100,
            slippage=disc_slip / 100,
            allowed_indicators=allowed_inds,
        )

        progress_bar = st.progress(0, text="Starting discovery…")

        def _disc_progress(completed: int, total: int) -> None:
            frac = min(completed / max(total, 1), 1.0)
            progress_bar.progress(frac, text=f"Trial {completed} / {total}…")

        with st.spinner("Running strategy discovery…"):
            runner.run(
                objective_fn=objective_fn,
                n_trials=disc_n_trials,
                n_jobs=1,
                progress_callback=_disc_progress,
            )

        progress_bar.progress(1.0, text=f"Done — {disc_n_trials} trials completed.")
        st.success(f"Search complete! Results saved to **data/discovery/{disc_study_name}.db**")

    # -------------------------------------------------------------------
    # 5. Leaderboard
    # -------------------------------------------------------------------
    leaderboard_df = runner.get_top_k_df(k=200)

    if leaderboard_df.empty:
        st.warning("No completed trials yet.")
        st.stop()

    st.subheader("Top Strategies — Leaderboard")

    # Build a grouped leaderboard: one row per unique-metrics group.
    # The "Strategies" column lists every variant that produced identical metrics.
    raw_rows = runner.get_top_k(k=200)

    def _fmt_pct(v):
        return f"{v * 100:.2f}%" if v == v else "—"
    def _fmt_ratio(v):
        return f"{v:.3f}" if (v == v and v < 1e8) else ("∞" if v >= 1e8 else "—")
    def _fmt_dollar(v):
        return f"${v:,.0f}"
    def _fmt_int(v):
        return int(v) if v == v else 0

    # Collapse rows into one entry per group
    groups: dict[int, list[dict]] = {}
    for row in raw_rows:
        groups.setdefault(row["group"], []).append(row)

    collapsed = []
    for group_id, members in groups.items():
        best = members[0]  # already sorted best-first within each group
        end_balance = disc_initial_capital * (1 + best.get("oos_total_return", 0))
        max_dd_dollar = disc_initial_capital * best.get("oos_max_drawdown", 0)
        strategies_str = "\n".join(f"• {m['summary']}" for m in members)
        collapsed.append({
            "Group": group_id,
            "Variants": len(members),
            "Strategies": strategies_str,
            "OOS End Balance": _fmt_dollar(end_balance),
            "OOS Sharpe": _fmt_ratio(best.get("oos_sharpe", float("nan"))),
            "OOS CAGR": _fmt_pct(best.get("oos_cagr", float("nan"))),
            "OOS Return": _fmt_pct(best.get("oos_total_return", float("nan"))),
            "OOS Max DD": _fmt_pct(best.get("oos_max_drawdown", float("nan"))),
            "OOS Max DD ($)": _fmt_dollar(max_dd_dollar),
            "OOS Win Rate": _fmt_pct(best.get("oos_win_rate", float("nan"))),
            "OOS PF": _fmt_ratio(best.get("oos_profit_factor", float("nan"))),
            "# Trades": _fmt_int(best.get("oos_num_trades", float("nan"))),
            "IS Score": _fmt_ratio(best.get("is_score", float("nan"))),
            "OOS Score": _fmt_ratio(best.get("value", float("nan"))),
        })

    display_df = pd.DataFrame(collapsed).set_index("Group")
    st.dataframe(
        display_df,
        use_container_width=True,
        column_config={
            "Strategies": st.column_config.TextColumn("Strategies", width="large"),
            "Variants": st.column_config.NumberColumn("Variants", help="Number of distinct configs with identical metrics"),
        },
    )

    with st.expander("📖 Metrics Guide — what do these numbers mean?"):
        st.markdown("""
**OOS = Out-of-Sample** — all metrics below are computed on the held-out test slice the strategy never saw during parameter search. Higher OOS scores mean the strategy generalises well, not just that it fit historical data.

---

#### OOS Sharpe
Annualised return divided by annualised volatility `(mean / std × √252)`. Measures return per unit of risk.

| Range | Interpretation |
|-------|---------------|
| < 0 | Loses money on average |
| 0 – 0.5 | Weak |
| 0.5 – 1.0 | Acceptable |
| 1.0 – 2.0 | Good |
| > 2.0 | Excellent (rare on genuine OOS data) |

---

#### OOS CAGR
Compound Annual Growth Rate — the annualised % return if equity grew at a constant rate.

| Range | Interpretation |
|-------|---------------|
| < 0% | Strategy lost money |
| 0 – 5% | Below risk-free rate (not worth the risk) |
| 5 – 15% | Competitive with passive index funds |
| 15 – 30% | Strong — warrants deeper validation |
| > 30% | Exceptional — verify for look-ahead bias |

---

#### OOS Total Return
Raw cumulative return over the entire OOS period (not annualised). Useful for comparing strategies tested on the same date range.

| Range | Interpretation |
|-------|---------------|
| < 0% | Net loss |
| 0 – 20% | Modest gain |
| > 20% | Meaningful gain — check how long the OOS period is |

---

#### OOS Max DD (Maximum Drawdown)
Largest peak-to-trough decline in equity. Shown as a negative percentage. Measures downside risk and how much pain you'd endure holding the strategy.

| Range | Interpretation |
|-------|---------------|
| 0 – −5% | Very low risk |
| −5 – −15% | Moderate — typical for equity strategies |
| −15 – −30% | High — requires strong risk tolerance |
| < −30% | Severe — likely not tradeable in practice |

---

#### OOS Win Rate
Percentage of active trading days (days where position ≠ 0) that closed with a positive return.

| Range | Interpretation |
|-------|---------------|
| < 40% | Below average — relies on large wins |
| 40 – 55% | Typical for trend-following strategies |
| 55 – 65% | Good |
| > 65% | Very high — check for overfitting |

---

#### OOS PF (Profit Factor)
Gross profit divided by gross loss. A value of 2.0 means the strategy made $2 for every $1 it lost.

| Range | Interpretation |
|-------|---------------|
| < 1.0 | Overall losing strategy |
| 1.0 – 1.5 | Marginal |
| 1.5 – 2.5 | Good |
| > 2.5 | Excellent |
| ∞ | No losing days recorded (common on short OOS periods — treat with caution) |

---

#### IS Score
In-Sample score on the **training slice** using the same target metric (Sharpe by default). Compare against OOS Score: a large IS–OOS gap suggests the strategy was overfit to the training data.

| IS − OOS gap | Interpretation |
|-------------|---------------|
| < 0.3 | Low overfitting |
| 0.3 – 0.8 | Moderate — common, still worth testing |
| > 0.8 | High overfitting — treat OOS result with scepticism |

---

#### # Trades
Number of active trading days in the OOS period. Very low counts (< 20) make all other metrics statistically unreliable.

| Count | Interpretation |
|-------|---------------|
| < 20 | Too few — metrics are noise |
| 20 – 100 | Sufficient for rough signal |
| > 100 | Statistically meaningful |
""")

    # -------------------------------------------------------------------
    # 6. Drill-down — equity curve for selected strategy
    # -------------------------------------------------------------------
    top_rows = runner.get_top_k(k=200)
    if top_rows:
        st.subheader("Equity Curve — Strategy Detail")
        trial_options = {
            f"Rank {r['rank']}: {r['summary']} (Trial #{r['trial_number']})": r
            for r in top_rows
        }
        selected_label = st.selectbox(
            "Select a strategy to visualise",
            list(trial_options.keys()),
            key="disc_selected",
        )
        selected_row = trial_options[selected_label]
        selected_config = {
            k: v for k, v in selected_row.items()
            if k not in {"rank", "trial_number", "value", "summary"}
            and not k.startswith("oos_")
            and not k.startswith("is_")
        }

        # Re-run full backtest on all data with selected config
        with st.spinner("Running selected strategy on full data…"):
            try:
                if strategy_type_key == "equity":
                    eq, ret = run_composite_backtest(
                        prices, selected_config, vix=vix_data,
                        fee=disc_fee / 100, slippage=disc_slip / 100,
                        initial_capital=disc_initial_capital,
                    )
                elif strategy_type_key == "vix":
                    eq, ret = run_vix_regime_backtest(
                        prices, vix_data,
                        fee=disc_fee / 100, slippage=disc_slip / 100,
                        **selected_config,
                    )
                elif strategy_type_key == "skew":
                    eq, ret = run_skew_contrarian_backtest(
                        prices, skew_data,
                        fee=disc_fee / 100, slippage=disc_slip / 100,
                        **selected_config,
                    )

                bnh_ret = prices["close"].pct_change().fillna(0.0)
                bnh_eq = (1 + bnh_ret).cumprod()
                full_metrics = compute_metrics(ret, eq)

                # Dollar curves — equity is already normalised (÷ initial_capital),
                # so multiply back to get the running account balance
                eq_dollar = eq * disc_initial_capital
                bnh_dollar = bnh_eq * disc_initial_capital

            except Exception as exc:
                st.error(f"Could not re-run strategy: {exc}")
                st.stop()

        end_balance   = disc_initial_capital * (1 + full_metrics["total_return"])
        bnh_end       = disc_initial_capital * (1 + float(bnh_eq.iloc[-1] - 1))
        max_dd_dollar = disc_initial_capital * full_metrics["max_drawdown"]

        # Metrics row — returns
        st.markdown("##### Performance")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sharpe", _ratio(full_metrics["sharpe"]))
        c2.metric("CAGR", _pct(full_metrics["cagr"]))
        c3.metric("Max DD", _pct(full_metrics["max_drawdown"]))
        c4.metric("Total Return", _pct(full_metrics["total_return"]),
                  delta=_delta_pct(full_metrics["total_return"], float(bnh_eq.iloc[-1] - 1)))

        # Metrics row — dollar balances
        st.markdown("##### Account Balance")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Starting Capital", f"${disc_initial_capital:,.0f}")
        b2.metric("Strategy End Balance", f"${end_balance:,.0f}",
                  delta=f"${end_balance - disc_initial_capital:+,.0f}")
        b3.metric("Buy & Hold End Balance", f"${bnh_end:,.0f}",
                  delta=f"${bnh_end - disc_initial_capital:+,.0f}")
        b4.metric("Max DD ($)", f"${max_dd_dollar:,.0f}")

        # Split marker
        split_idx = int(len(prices) * disc_train_pct / 100)
        split_date = prices.index[split_idx] if split_idx < len(prices) else None

        fig_disc = go.Figure()
        if split_date:
            fig_disc.add_vrect(
                x0=split_date, x1=prices.index[-1],
                fillcolor="rgba(255,140,0,0.07)", layer="below", line_width=0,
                annotation_text="OOS", annotation_position="top left",
            )
        fig_disc.add_trace(go.Scatter(
            x=bnh_dollar.index, y=bnh_dollar.values,
            name="Buy & Hold",
            line=dict(color="#555", width=1.5, dash="dot"),
            hovertemplate="%{x|%Y-%m-%d}  $%{y:,.0f}<extra>B&H</extra>",
        ))
        fig_disc.add_trace(go.Scatter(
            x=eq_dollar.index, y=eq_dollar.values,
            name="Selected Strategy",
            line=dict(color="#2E86AB", width=2.5),
            hovertemplate="%{x|%Y-%m-%d}  $%{y:,.0f}<extra>Strategy</extra>",
        ))
        if split_date:
            fig_disc.add_vline(
                x=split_date.timestamp() * 1000,
                line=dict(color="rgba(255,140,0,0.6)", width=2, dash="dash"),
                annotation_text="Train/Test split",
            )
        fig_disc.update_layout(
            title=f"Selected Strategy vs Buy & Hold — {disc_ticker} (Starting: ${disc_initial_capital:,.0f})",
            xaxis_title="Date", yaxis_title="Account Balance ($)",
            height=480, hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis=dict(tickformat="$,.0f"),
            margin=dict(l=20, r=20, t=60, b=20),
        )
        st.plotly_chart(fig_disc, use_container_width=True)
        st.caption(
            "Orange shaded region = OOS test period. "
            "Strategy was discovered using only the training period (left of dashed line)."
        )

        # Full parameter breakdown
        with st.expander("Full Strategy Parameters"):
            st.json(selected_config)
