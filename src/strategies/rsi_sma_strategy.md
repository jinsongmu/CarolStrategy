# RSI + SMA Strategy

## What It Does

A **momentum crossover** strategy that goes long when RSI crosses upward through a threshold while price is above the 20-day SMA, and exits when RSI crosses back down. Long-only; flat (cash) otherwise.

The SMA acts as a trend filter — it prevents buying into a momentum signal during a downtrend, reducing false positives from counter-trend bounces.

---

## Trading Logic

### Entry — RSI crossover UP + price above SMA

```
BUY when:
  RSI crosses UP through rsi_entry_level (default 50)
  AND close > SMA(sma_period)  (trend confirmed)
```

- RSI crossing 50 upward = momentum turning positive
- Price above SMA20 = underlying trend is up
- Both conditions must be true simultaneously

### Exit — RSI crossover DOWN

```
EXIT when:
  RSI crosses DOWN through rsi_exit_level (default 50)
```

- RSI crossing 50 downward = momentum exhausted
- No SMA filter on exit — exits on momentum signal alone
- Goes flat (cash); no short selling

### Why RSI 50 instead of 30/70?

RSI extremes (30/70) are avoided for daily SPX data because the index rarely reaches those levels, resulting in too few trades to be statistically meaningful. The midline (50/50) generates a usable number of signals while still filtering noise.

### Position States

- **In position (1.0)**: after a buy signal, until exit signal
- **Flat (0.0)**: default; carries forward until next buy signal

---

## Parameter Sensitivity

### RSI Period (default 14)

**Short period (e.g. 7):**
- RSI reacts faster to price changes
- More signals, more whipsaws, higher turnover and costs
- Better in fast-moving markets

**Long period (e.g. 21):**
- RSI is smoother, slower to trigger
- Fewer signals, less noise, lower turnover
- May lag meaningful entries in trending markets

### RSI Entry / Exit Level (default 50/50)

**Lower entry level (e.g. 40):**
- Enters earlier in a recovery; catches more of the move
- More false positives — may enter during bear market bounces

**Higher entry level (e.g. 60):**
- Waits for stronger momentum confirmation
- Enters later, misses early part of the move, but higher quality signals

### SMA Period (default 20, not grid-searched)

**Short SMA (e.g. 10):**
- More reactive trend filter; allows entries sooner after trend shifts
- May flip rapidly in choppy markets

**Long SMA (e.g. 50):**
- Stricter trend filter; only allows entries during established uptrends
- Misses early-stage recoveries

---

## Cost Model

`0.10% exchange fee + 0.05% slippage = 0.15% per action`

Applied **separately** on entry AND exit:
- Entry: costs 0.15% of position value
- Exit: costs 0.15% of position value
- Full round-trip cost: **0.30%**

Costs are deducted on every position transition (signal change from 0→1 or 1→0).

---

## Optimization

**Walk-forward optimization** is used — unlike the covered call experiment, RSI/SMA parameters are automatically tuned:

- A parameter grid is searched over `rsi_period`, `rsi_entry_level`, and `rsi_exit_level`
- The grid search is run on a rolling in-sample window
- Best parameters are applied out-of-sample for the next period
- `sma_period` is fixed at 20 and not grid-searched

This prevents overfitting to the full backtest period and better simulates live trading conditions.

---

## Key Parameters

| Parameter | Tunable | Default | Description |
|---|---|---|---|
| `rsi_period` | Yes | 14 | RSI look-back window |
| `rsi_entry_level` | Yes | 50.0 | RSI crosses UP through this → BUY |
| `rsi_exit_level` | Yes | 50.0 | RSI crosses DOWN through this → EXIT |
| `sma_period` | No | 20 | Trend filter SMA window (fixed) |
| Exchange fee | No | 0.10% | Per action |
| Slippage | No | 0.05% | Per action |

---

## Relevant Files

- [`rsi_sma_strategy.py`](rsi_sma_strategy.py) — signal generation and backtest engine
