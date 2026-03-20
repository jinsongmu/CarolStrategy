# CarolStrategy

A modular options and equity backtesting framework with an interactive Streamlit dashboard. Combines two tracks:

- **Retail Track** — RSI crossover + SMA filter on daily SPX, with walk-forward optimization
- **Options Experiments** — Monthly premium-selling strategies (covered call, iron condor) and volatility-regime strategies, all priced via Black-Scholes using live VIX data

---

## Strategies

| Strategy | Type | Doc |
|---|---|---|
| RSI + SMA Crossover | Momentum / Long-only | [rsi_sma_strategy.md](src/strategies/rsi_sma_strategy.md) |
| Covered Call | Monthly income / Buy-write | [covered_call.md](src/strategies/covered_call.md) |
| Iron Condor | Monthly premium selling / Neutral | [iron_condor.md](src/strategies/iron_condor.md) |
| VIX Regime Switcher | Volatility-based position sizing | [vix_regime.md](src/strategies/vix_regime.md) |
| SKEW Contrarian | Sentiment / Contrarian long | [skew_contrarian.md](src/strategies/skew_contrarian.md) |

Each doc covers trading logic, entry/exit conditions, parameter sensitivity, cost model, and optimization approach.

---

## Architecture

```
┌─────────────────────────────────────────────┐
│              UI Layer  (app.py)             │
│         Streamlit + Plotly dashboard        │
└────────────────────┬────────────────────────┘
                     │
       ┌─────────────┼─────────────┐
       ▼             ▼             ▼
┌────────────┐ ┌──────────┐ ┌──────────────────┐
│ Data Layer │ │ Signals  │ │ Strategy Layer   │
│            │ │          │ │                  │
│ yfinance   │ │ RSI, SMA │ │ RSISMAStrategy   │
│ OptionsDx  │ │ EMA, ATR │ │ CoveredCall      │
│ DataAligner│ │ VIX/SKEW │ │ IronCondor       │
└─────┬──────┘ └────┬─────┘ │ VIXRegime        │
      │              │       │ SKEWContrarian   │
      └──────────────┴──────►└────────┬─────────┘
                                      ▼
                          ┌───────────────────────┐
                          │  Backtest / Engine    │
                          │  WalkForwardEngine    │
                          │  Metrics / Trade Log  │
                          └───────────────────────┘
```

---

## Project Structure

```
CarolStrategy/
├── app.py                          # Streamlit dashboard entry point
├── requirements.txt
├── design.md                       # Full system design document
├── config/
│   └── settings.yaml               # Paths, params, strategy configs
├── src/
│   ├── data/
│   │   ├── yfinance_loader.py      # SPX daily OHLCV via yfinance (^GSPC)
│   │   ├── optionsdx_loader.py     # Parse OptionsDx options chain format
│   │   ├── price_loader.py         # SPX underlying OHLCV from chain
│   │   └── data_aligner.py         # Align options chain to price bar
│   ├── signals/
│   │   ├── base_signal.py          # Signal dataclass + BaseSignalGenerator ABC
│   │   ├── technical_signals.py    # ta indicators (EMA, RSI, BB, ATR, ADX, VWAP)
│   │   └── regime_filter.py        # VIX regime filter
│   ├── strategies/
│   │   ├── base_strategy.py        # Abstract interface (FEE=0.10%, SLIP=0.05%)
│   │   ├── rsi_sma_strategy.py     # RSI crossover + SMA filter
│   │   ├── covered_call.py         # Monthly short call, Black-Scholes pricing
│   │   ├── iron_condor.py          # Monthly 4-leg premium selling
│   │   ├── vix_regime.py           # 3-regime position sizing via VIX
│   │   └── skew_contrarian.py      # Contrarian long via SKEW Z-score
│   ├── backtest/
│   │   ├── walk_forward.py         # WalkForwardEngine — rolling 12m/3m folds
│   │   ├── vix_regime_engine.py    # VIX regime backtest engine
│   │   ├── iron_condor_engine.py   # Iron condor backtest engine
│   │   └── skew_engine.py          # SKEW contrarian engine
│   ├── results/
│   │   └── metrics.py              # Sharpe, max DD, CAGR, win rate, profit factor
│   └── utils/
│       └── black_scholes.py        # Option pricing and delta-to-strike mapping
└── tests/
    ├── test_data_aligner.py
    ├── test_price_loader.py
    └── test_optionsdx_loader.py
```

---

## Getting Started

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the dashboard

```bash
streamlit run app.py
# or
./start_server.sh
```

Then open `http://localhost:8501` in your browser.

---

## Cost Model

All strategies use a consistent cost model applied per trade action:

| Cost | Rate |
|---|---|
| Exchange fee | 0.10% |
| Slippage | 0.05% |
| **Total per action** | **0.15%** |

For equity strategies (RSI+SMA, VIX Regime, SKEW Contrarian): applied on entry and exit separately (0.30% round-trip).

For options strategies (Covered Call, Iron Condor): applied per option leg open and close. Iron condor costs 4× per action due to 4 legs.

---

## Performance Metrics

All strategies report:

| Metric | Description |
|---|---|
| Total Return | Cumulative return from 1.0 |
| CAGR | Annualized return |
| Sharpe Ratio | Risk-adjusted return (annualized) |
| Max Drawdown | Largest peak-to-trough decline |
| Win Rate | % of days / cycles with positive return |
| Profit Factor | Gross profit / gross loss |

---

## Data Sources

| Source | Used For |
|---|---|
| `^GSPC` via yfinance | SPX daily OHLCV (underlying returns) |
| `^VIX` via yfinance | Implied volatility proxy for Black-Scholes pricing |
| `^SKEW` via yfinance | CBOE SKEW Index for contrarian signal |
| OptionsDx (local CSV) | Historical options chain for 0DTE strategies |
