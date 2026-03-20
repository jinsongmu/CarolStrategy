# SKEW Contrarian Strategy

## What It Does

A **sentiment-based contrarian** strategy that uses the CBOE SKEW Index (^SKEW) as a fear gauge. When the market is extremely fearful (high SKEW), it goes long — betting that the fear is overblown and a recovery is near. When complacency returns (low SKEW Z-score), it exits to cash.

The core idea: extreme put-buying pressure (high SKEW) tends to be a **contrarian bullish signal** historically.

---

## Background: What Is the SKEW Index?

The CBOE SKEW Index measures the implied volatility differential between out-of-the-money (OTM) puts and at-the-money (ATM) options on the S&P 500.

- **High SKEW**: market participants are paying a large premium for OTM put protection → they fear a tail event
- **Low SKEW**: OTM puts are cheap relative to ATM options → the market is relatively calm

Historically, when SKEW spikes to extremes, actual drawdowns have tended to be short-lived. The strategy exploits this by **buying into fear**.

---

## Trading Logic

### Signal Computation

Rather than using the raw SKEW level (which drifts over time), the strategy normalizes it using a **rolling Z-score**:

```
Z = (SKEW − rolling_mean(skew_window)) / rolling_std(skew_window)
```

Default `skew_window` = 60 days. This makes the signal adaptive — "high" means high relative to recent history, not an absolute threshold.

### Entry — extreme fear

```
IF Z ≥ z_entry (default 1.5):
  go 100% long  (contrarian buy)
```

Z ≥ 1.5 means SKEW is 1.5 standard deviations above its recent average — unusually elevated fear.

### Hold — no change

```
IF z_exit < Z < z_entry:
  hold current position (no action)
```

Hysteresis band: once in a trade, don't exit until Z actually falls to `z_exit`. This avoids whipsawing in and out if Z oscillates near the entry threshold.

### Exit — complacency

```
IF Z ≤ z_exit (default 0.0):
  go 0% long (flat / cash)
```

Z ≤ 0 means SKEW has fallen back to or below its rolling average — fear has subsided, edge is gone.

---

## Parameter Sensitivity

### skew_window (default 60 days)

**Short window (e.g. 20 days):**
- Z-score reacts faster to recent SKEW changes
- More sensitive; enters and exits on shorter-lived spikes
- Higher turnover, more noise, more costs

**Long window (e.g. 120 days):**
- Z-score is slower to move; only triggers on sustained extremes
- Fewer signals, lower turnover, potentially higher quality trades
- May miss shorter spike-and-recover episodes

### z_entry (default 1.5)

**Lower z_entry (e.g. 1.0):**
- Enters on less extreme fear readings
- More frequent signals; catches more recoveries but also more false positives
- More time in the market

**Higher z_entry (e.g. 2.0):**
- Only enters on truly extreme fear (rarer)
- Fewer but potentially higher-conviction signals
- Spends more time in cash; misses moderate fear episodes

### z_exit (default 0.0)

**Lower z_exit (e.g. −0.5):**
- Holds the position longer after entry; stays through more of the recovery
- More upside capture, but also more downside if fear continues rising

**Higher z_exit (e.g. 0.5):**
- Exits faster once SKEW normalizes
- Locks in gains sooner; may miss remaining upside after initial recovery

### Spread between z_entry and z_exit

A wide spread (e.g. 1.5 entry / −0.5 exit) creates a large hysteresis band — once in, stays in for extended periods. A tight spread (e.g. 1.2 / 0.8) causes rapid entry/exit cycling if Z oscillates near the thresholds, increasing costs.

---

## Cost Model

`0.10% exchange fee + 0.05% slippage = 0.15% per position-size unit traded`

Same proportional cost model as VIX Regime:
- Going from 0% → 100% costs 0.15%
- Going from 100% → 0% costs 0.15%
- No partial sizing — position is binary (0 or 1)

---

## Optimization

**No automatic optimization.** Parameters are set manually via the Streamlit sidebar. The experiment is designed for manual exploration:

- Adjust `skew_window`, `z_entry`, and `z_exit` to tune signal sensitivity
- Compare SKEW Contrarian equity curve vs Buy-and-Hold
- View the Z-score and regime timeline chart to see when signals fired historically

The key question: *does the SKEW Index reliably predict short-term recoveries after fear spikes, and is that edge durable enough to outperform Buy-and-Hold after costs?*

---

## Key Parameters

| Parameter | Range | Default | Description |
|---|---|---|---|
| `skew_window` | 20 – 120 days | 60 | Rolling window for Z-score normalization |
| `z_entry` | 0.5 – 3.0 | 1.5 | Z-score above which → go long |
| `z_exit` | −1.0 – 1.0 | 0.0 | Z-score below which → go flat |
| Exchange fee | Any % | 0.10% | Per position-unit traded |
| Slippage | Any % | 0.05% | Per position-unit traded |
| SKEW source | Fixed | ^SKEW | CBOE SKEW Index |

---

## Relevant Files

- [`skew_contrarian.py`](skew_contrarian.py) — Z-score computation, position logic, backtest engine
