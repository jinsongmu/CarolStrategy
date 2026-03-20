# SPX Walk-Forward Backtesting System — Design

## Overview

A modular backtesting framework combining two tracks:

1. **Retail Walk-Forward Track** — RSI crossover + 20-period SMA filter on SPX daily OHLCV (yfinance), with a rolling walk-forward optimisation engine and a Streamlit/Plotly interactive dashboard.
2. **Options 0DTE Track** — **ta** for signal generation on the underlying and **Optopsy** for options P&L simulation against **OptionsDx** historical data.

---

## Architecture

```
┌───────────────────────────────────────────────────────────────────┐
│                       UI Layer  (app.py)                          │
│              Streamlit + Plotly                                   │
│  st.progress  │  Gantt Chart  │  Metrics Side-by-Side  │  Equity  │
└─────────────────────────────┬─────────────────────────────────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         ▼                     ▼                     ▼
┌────────────────┐  ┌──────────────────┐  ┌──────────────────────────┐
│  Data Layer    │  │  Signal Layer    │  │  Strategy Layer          │
│                │  │                  │  │                          │
│ yfinance_      │  │ TechnicalSignals │  │ BaseStrategy             │
│  loader.py     │  │ (ta library)     │  │  ├─ RSISMAStrategy       │
│OptionsDxLoader │  │ VIXRegimeFilter  │  │  ├─ IronCondor0DTE       │
│ SPXPriceLoader │  │                  │  │  ├─ BullPutSpread0DTE    │
│ DataAligner    │  └────────┬─────────┘  │  └─ Strangle0DTE        │
└───────┬────────┘           │            └────────────┬─────────────┘
        │                    └──────────┬──────────────┘
        │                               ▼
        │                  ┌────────────────────────────┐
        │                  │  Backtest / Engine Layer   │
        │                  │                            │
        │                  │  WalkForwardEngine         │
        └─────────────────►│   ├─ _generate_folds()    │
                           │   ├─ _optimise() (grid)   │
                           │   └─ run()                │
                           │  (Optopsy core — 0DTE)    │
                           └────────────┬───────────────┘
                                        │
                           ┌────────────▼───────────────┐
                           │   Results Layer            │
                           │   compute_metrics()        │
                           │   TradeLog / Report        │
                           └────────────────────────────┘
```

---

## Project Structure

```
CarolStrategy/
├── app.py                         # Streamlit dashboard entry point
├── backtest_runner.py             # CLI entry point (0DTE track)
├── requirements.txt
├── config/
│   └── settings.yaml              # Paths, params, strategy configs
├── data/
│   ├── raw/                       # OptionsDx .csv files (gitignored)
│   └── processed/                 # Cached parquet + yfinance files
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── yfinance_loader.py     # SPX daily OHLCV via yfinance (^GSPC)
│   │   ├── optionsdx_loader.py    # Parse OptionsDx format
│   │   ├── price_loader.py        # SPX underlying OHLCV from chain
│   │   └── data_aligner.py        # Align options chain to price bar
│   ├── signals/
│   │   ├── base_signal.py         # Signal dataclass + BaseSignalGenerator ABC
│   │   ├── technical_signals.py   # ta indicators (EMA, RSI, BB, ATR, ADX, VWAP)
│   │   └── regime_filter.py       # VIX regime filter
│   ├── strategies/
│   │   ├── base_strategy.py       # Abstract interface (FEE=0.10%, SLIP=0.05%)
│   │   ├── rsi_sma_strategy.py    # RSI crossover + SMA filter (retail track)
│   │   ├── iron_condor.py         # Wraps optopsy.iron_condor()
│   │   ├── credit_spread.py       # Wraps optopsy.short_put_spread() / short_call_spread()
│   │   └── strangle.py            # Wraps optopsy.short_strangles()
│   ├── backtest/
│   │   ├── walk_forward.py        # WalkForwardEngine — rolling 12m/3m optimisation
│   │   ├── engine.py              # Orchestrates Optopsy calls (0DTE)
│   │   ├── position_sizer.py      # Kelly / fixed-frac sizing
│   │   └── filters.py             # Entry/exit gate logic
│   └── results/
│       ├── metrics.py             # Sharpe, max DD, CAGR, win rate, profit factor
│       ├── trade_log.py           # Per-trade ledger
│       └── report.py              # HTML / matplotlib report
├── notebooks/
│   └── exploration.ipynb
└── tests/
    ├── test_signals.py
    ├── test_strategies.py
    └── test_engine.py
```

---

## Component Details

### 1. Data Layer — `optionsdx_loader.py`, `price_loader.py`, `data_aligner.py`

| Responsibility | Detail |
|---|---|
| Parse OptionsDx CSVs | Standard columns: `quote_date`, `expiration`, `strike`, `option_type`, `bid`, `ask`, `iv`, `delta`, `gamma`, `theta`, `vega`, `underlying_last` |
| Filter 0DTE | Keep rows where `expiration == quote_date` |
| Build chain | Group by `(quote_date, strike, option_type)` |
| Cache | Serialize to `.parquet` for fast re-runs |

#### `data_aligner.py` — DataAligner

OptionsDx options chain snapshots and SPX price bars operate at different cadences (e.g., 15-min chain vs. 1-min price bars). `DataAligner` joins them into a single, analysis-ready daily snapshot before any signal or strategy logic runs.

**Responsibilities:**

| Step | Detail |
|---|---|
| Time alignment | For a given `entry_time`, find the closest matching chain snapshot and price bar using forward-fill or nearest-timestamp join |
| Enrichment | Attach current SPX price and computed signal values (RSI, EMA, ATR, VWAP) to each chain row |
| Completeness validation | Flag days where chain is missing ATM strikes or price data has gaps; engine skips flagged days |
| Unified output | Emit a `DailySnapshot` dict consumed by the engine |

**Output structure:**

```python
{
  "date": "2023-06-15",
  "entry_time": "09:45",
  "spx_price": 4385.20,
  "signals": {
    "rsi": 62.4,
    "adx": 18.1,
    "ema_cross": "bullish",
    "atr": 12.3,
    "vwap": 4380.10
  },
  "chain": pd.DataFrame(...)   # 0DTE options chain for that day/time
}
```

**Why it is isolated:** keeps messy timestamp join logic out of the engine and strategies, and makes the alignment logic independently testable.

---

### 2. Signal Layer — `technical_signals.py`

Entry signals are generated on SPX 1-minute or 5-minute OHLCV bars using `ta`.

| Signal | Indicator | Library Call | Use |
|---|---|---|---|
| Trend | EMA 9/21 cross | `ta.trend.EMAIndicator(close, 9).ema_indicator()` | Directional bias |
| Momentum | RSI | `ta.momentum.RSIIndicator(close, 14).rsi()` | Overbought/sold |
| Volatility | Bollinger Bands | `ta.volatility.BollingerBands(close, 20, 2)` | Mean reversion range |
| VWAP | VWAP | `ta.volume.VolumeWeightedAveragePrice(high, low, close, vol)` | Intraday anchor |
| ATR | ATR | `ta.volatility.AverageTrueRange(high, low, close, 14).average_true_range()` | Stop/width sizing |
| Regime | ADX | `ta.trend.ADXIndicator(high, low, close, 14).adx()` | Trending vs ranging |

Signal output is a **daily decision signal** (`SELL_PREMIUM`, `BUY_PREMIUM`, `NEUTRAL`) computed at a configurable entry time (e.g., 09:45 ET).

### 3. Strategy Layer

Optopsy already provides all the core strategy structures we need (`iron_condor`, `short_call_spread`, `short_put_spread`, `short_strangles`, etc.). Our strategy layer does **not** re-implement these structures — it wraps Optopsy calls with three things Optopsy does not provide:

1. **Strike selection** — picks the right strikes from the chain based on delta targets or signal values
2. **Entry conditions** — gates each Optopsy call behind signal logic (RSI, EMA, ADX)
3. **Position management** — enforces intraday profit targets and stop losses (Optopsy runs to expiry by default)

#### Interface

```python
class BaseStrategy(ABC):
    def entry_condition(self, signal: Signal) -> bool
        """Return True if signals permit entering a position today."""

    def select_strikes(self, chain: pd.DataFrame, signal: Signal) -> pd.DataFrame
        """Filter the chain to the exact rows Optopsy needs for this strategy."""

    def run(self, chain: pd.DataFrame, signal: Signal) -> pd.DataFrame
        """Call the appropriate Optopsy function and return raw P&L results."""

    def apply_exit_rules(self, results: pd.DataFrame) -> pd.DataFrame
        """Apply profit target and stop-loss filters to Optopsy output."""
```

#### Implemented Strategies

| Strategy | Optopsy Call | Entry Signal | Strike Selection | Exit Rules |
|---|---|---|---|---|
| `IronCondor0DTE` | `optopsy.iron_condor()` | Low ADX (ranging) | 4 legs at ±`target_delta` from ATM | Close at 50% max profit or 2× credit stop |
| `BullPutSpread0DTE` | `optopsy.short_put_spread()` | EMA bullish + RSI < 65 | Short put at `target_delta`, long put `width` points lower | Close at 50% profit or 2× credit stop |
| `BearCallSpread0DTE` | `optopsy.short_call_spread()` | EMA bearish + RSI > 35 | Short call at `target_delta`, long call `width` points higher | Close at 50% profit or 2× credit stop |
| `Strangle0DTE` | `optopsy.short_strangles()` | High IV rank + RSI extreme | OTM call + put each at `target_delta` | Close at 50% profit or 2× credit stop |

#### Strike Selection Detail

Each strategy's `select_strikes()` uses the `delta` column from the OptionsDx chain to find the nearest available strike to the configured `target_delta`:

```python
def _nearest_delta_strike(chain, option_type, target_delta):
    legs = chain[chain["option_type"] == option_type].copy()
    legs["delta_diff"] = (legs["delta"].abs() - abs(target_delta)).abs()
    return legs.nsmallest(1, "delta_diff")
```

#### Position Management Detail

Optopsy returns a P&L DataFrame keyed by entry/exit date. `apply_exit_rules()` post-processes this to simulate intraday closes:

| Rule | Logic |
|---|---|
| Profit target | If unrealised P&L ≥ `profit_target_pct × max_profit` at any snapshot, mark closed at that time |
| Stop loss | If unrealised loss ≥ `stop_loss_pct × credit_received`, mark closed at that time |
| Time stop | Force close at `exit_time` (default 15:45 ET) regardless of P&L |

---

> **TODO — Upstream Contributions to Optopsy** *(not in Phase 2)*
>
> The following strategies are not currently in Optopsy and are candidates for contribution as pull requests after validation:
>
> | Strategy | Structure | Why Useful |
> |---|---|---|
> | **Broken Wing Butterfly (BWB)** | Asymmetric butterfly — wider wing on one side, entered for a net credit | Directional bias with no upside/downside risk; very common 0DTE structure |
> | **Jade Lizard** | Short OTM put + short OTM call spread | Collects large credit with no upside risk; undefined downside |

### 4. Backtesting Engine — `engine.py`

Wraps **Optopsy** for options P&L calculation:

```
For each trading day:
  1. Load SPX price bars → compute ta signals
  2. Apply regime filter (skip if VIX > threshold)
  3. Query signal → strategy.entry_condition()
  4. strategy.select_strikes() → build legs from OptionsDx chain
  5. Pass legs to Optopsy → simulate fill at (bid+ask)/2
  6. Track intraday via Optopsy position manager
  7. strategy.exit_condition() → close at stop-loss, target, or expiry
  8. Record trade to TradeLog
```

### 5. Risk & Filter Layer — `filters.py`

| Filter | Logic |
|---|---|
| VIX Regime | Skip entries if VIX > 30 (or configurable) |
| Max Daily Loss | Stop trading after N losses in a day |
| Delta Neutral Gate | Reject entry if net delta > threshold |
| Liquidity Filter | Min open interest and bid/ask spread check |

### 6. Results Layer — `metrics.py`

| Metric | Formula |
|---|---|
| Net P&L | Sum of all trade P&Ls |
| Win Rate | Winning trades / total trades |
| Avg Win / Avg Loss | Payoff ratio |
| Sharpe Ratio | `(mean_return - Rf) / std_return` annualized |
| Max Drawdown | Peak-to-trough equity curve |
| Profit Factor | Gross profit / gross loss |
| Expected Value | `win_rate × avg_win - loss_rate × avg_loss` |

---

## Configuration — `settings.yaml`

```yaml
data:
  optionsdx_path: "data/raw/spx_0dte/"
  price_path: "data/raw/spx_1min.csv"
  cache_path: "data/processed/"

backtest:
  start_date: "2022-01-01"
  end_date: "2024-12-31"
  entry_time: "09:45"
  exit_time: "15:45"
  initial_capital: 100000

signals:
  ema_fast: 9
  ema_slow: 21
  rsi_period: 14
  rsi_oversold: 35
  rsi_overbought: 65
  adx_threshold: 20        # below = ranging

filters:
  max_vix: 30
  min_open_interest: 100
  max_bid_ask_spread: 0.10

strategy:
  name: "iron_condor"      # or credit_spread, strangle
  target_delta: 0.10       # short leg delta
  profit_target_pct: 0.50  # close at 50% max profit
  stop_loss_pct: 2.00      # close at 2x credit received

position_sizing:
  method: "fixed_fraction"
  risk_per_trade_pct: 0.01
```

---

## Retail Strategy — `rsi_sma_strategy.py`

### Logic

| Step | Detail |
|---|---|
| Indicator 1 | RSI(`rsi_period`) computed on daily close |
| Indicator 2 | SMA(`sma_period=20`) — fixed trend filter, not grid-searched |
| Entry signal | RSI crosses **up** through `rsi_oversold` AND `close > SMA20` → BUY (enter long) |
| Exit signal | RSI crosses **down** through `rsi_overbought` → SELL (go flat) |
| Bias | Long-only; position is either 1 (in) or 0 (flat) |

### Cost deduction (enforced on every trade action)

| Cost | Rate | Applied |
|---|---|---|
| Exchange fee | 0.10% | On entry AND on exit separately |
| Slippage | 0.05% | On entry AND on exit separately |
| **Round-trip total** | **0.30%** | 2 × (0.10% + 0.05%) |

---

## Walk-Forward Optimisation Engine — `walk_forward.py`

### Purpose

Prevents curve fitting by ensuring RSI parameters are **always optimised on data the test never sees**.

### Algorithm

```
For each fold:
  1. IN-SAMPLE  (12 months): grid-search RSI params → maximise Sharpe
  2. OUT-OF-SAMPLE (3 months): apply winning params blindly → collect returns
  3. Advance fold window by 3 months and repeat

Stitch every OOS return stream end-to-end → single honest equity curve
```

### Parameter search grid (36 combinations per fold)

| Parameter | Search values |
|---|---|
| `rsi_period` | 7, 10, 14, 21 |
| `rsi_oversold` | 25, 30, 35 |
| `rsi_overbought` | 60, 65, 70 |
| `sma_period` | 20 (fixed) |

### Fold layout (default: Jan 2024 → today)

| Fold | Train window (12 m) | Test window (3 m) |
|---|---|---|
| 1 | Jan 2024 – Dec 2024 | Jan 2025 – Mar 2025 |
| 2 | Apr 2024 – Mar 2025 | Apr 2025 – Jun 2025 |
| 3 | Jul 2024 – Jun 2025 | Jul 2025 – Sep 2025 |
| 4 | Oct 2024 – Sep 2025 | Oct 2025 – Dec 2025 |
| 5 | Jan 2025 – Dec 2025 | Jan 2026 – Mar 2026 |

---

## UI Layer — `app.py`

Built with **Streamlit** and **Plotly**. Launched with `streamlit run app.py`.

### Components

| Component | Library | Detail |
|---|---|---|
| Live fold progress | `st.progress` | Updates after each fold; shows `fold X / N` |
| Walk-forward Gantt | `px.timeline` | Blue = training windows, orange = blind-test windows |
| Metrics comparison | `st.columns` + `st.metric` | Side-by-side: naïve in-sample vs walk-forward OOS; delta annotations |
| Equity curves | `go.Scatter` (Plotly) | Large chart; both curves overlaid; OOS windows shaded orange; fold boundaries dotted |

### Equity curve definitions

| Curve | Definition |
|---|---|
| **Naïve In-Sample** | Full-period backtest with fixed RSI(14/30/70) — no optimisation, no walk-forward; illustrates potential curve-fit result |
| **Walk-Forward OOS** | OOS return streams from all folds stitched together; built strictly from data the optimiser never trained on |

---

## Dependencies — `requirements.txt`

```
optopsy>=2.0
ta>=0.11
pandas>=2.0
numpy>=1.26
pyarrow>=14.0          # parquet caching
pyyaml>=6.0
matplotlib>=3.8
seaborn>=0.13
pytest>=8.0
yfinance>=0.2          # SPX daily OHLCV
streamlit>=1.35        # UI dashboard
plotly>=5.20           # interactive charts (Gantt, equity curves)
```

---

## Implementation Phases

| Phase | Deliverable | Status |
|---|---|---|
| **1 — Data** | `OptionsDxLoader` + `DataAligner`, validate chain integrity | Done |
| **2 — Signals** | `TechnicalSignals` with ta, unit-tested | Done |
| **3 — Retail Strategy** | `RSISMAStrategy` — RSI crossover + SMA filter, cost model | Done |
| **4 — Walk-Forward Engine** | `WalkForwardEngine` — 12m train / 3m test, grid search, OOS stitching | Done |
| **5 — Metrics** | `compute_metrics()` — Sharpe, CAGR, max DD, win rate, profit factor | Done |
| **6 — UI Dashboard** | `app.py` — Streamlit: progress bar, Gantt, side-by-side metrics, equity curves | Done |
| **7 — 0DTE Strategy** | `BaseStrategy` interface; `IronCondor0DTE` — strike selection, Optopsy call, exit rules | Pending |
| **8 — 0DTE Engine** | Full backtest loop, `TradeLog`, VIX filters, position sizing | Pending |
| **9 — Reporting** | Per-trade breakdown, HTML report | Pending |
| **10 — 0DTE Optimization** | Parameter sweep across signal thresholds and strike widths | Pending |
| **11 — Option A: Covered Call** | `covered_call.py` + `black_scholes.py` — monthly short call at target delta; Black-Scholes pricing via ^VIX; event-based equity; trade log; Streamlit UI with equity comparison | Done |
| **12 — Option B: VIX Regime Switcher** | Strategy that rotates SPX exposure (100% / 50% / 0%) based on VIX regime thresholds (low / normal / elevated); walk-forward optimises the VIX boundaries; gantt-style regime timeline chart | Done |
| **13 — Option C: Iron Condor Simulator** | Monthly SPX iron condor (short OTM call spread + short OTM put spread); Black-Scholes leg pricing via ^VIX; configurable wing deltas and width; 50%-profit / 2×-loss exit rules; P&L distribution histogram | Done |
| **14 — Option D: SKEW Contrarian** | Uses CBOE SKEW Index (^SKEW) as an options-sentiment proxy; rolling Z-score of SKEW; go 100% long when Z ≥ entry threshold (extreme tail-risk hedging = contrarian buy), flat when Z ≤ exit threshold; walk-forward optimises window and thresholds; scatter chart of Z-score vs forward SPX return | Done |
