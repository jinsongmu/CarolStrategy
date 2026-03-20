# VIX Regime Switcher Strategy

## What It Does

A **volatility-based position sizing** strategy that scales equity exposure up or down based on the current VIX level. When volatility is low, it holds full equity exposure. When volatility spikes, it reduces or eliminates exposure to protect capital.

The underlying logic: high VIX = high risk = reduce exposure; low VIX = low risk = full exposure.

---

## Trading Logic

### Regime Definitions

| VIX Level | Position | Regime |
|---|---|---|
| VIX < `vix_low` (default 15) | 100% long | Low vol / risk-on |
| `vix_low` ≤ VIX < `vix_high` (default 25) | 50% long | Elevated vol / defensive |
| VIX ≥ `vix_high` | 0% long | Vol spike / risk-off / cash |

VIX data is forward-filled to align with the underlying's trading calendar (handles weekends and holidays).

### Daily Mechanics

1. Look up the VIX close for each date
2. Assign the target position (1.0 / 0.5 / 0.0)
3. Apply that position to the underlying's daily return
4. Deduct cost proportionally to the size of any position change

There are no fixed entry/exit signals — position shifts automatically whenever VIX crosses a threshold.

---

## Parameter Sensitivity

### vix_low (default 15)

**Lower vix_low (e.g. 12):**
- Tighter definition of "calm" — switches to defensive mode earlier
- Spends more time at 50% exposure; gives up more upside in normal markets

**Higher vix_low (e.g. 18):**
- Stays fully invested longer; captures more of bull market returns
- Slower to react when volatility starts rising

### vix_high (default 25)

**Lower vix_high (e.g. 20):**
- Goes to cash more aggressively; better downside protection
- May exit too early during short-lived VIX spikes, missing the recovery

**Higher vix_high (e.g. 30):**
- Stays partially invested deeper into volatility spikes
- More upside capture in spike-and-recover scenarios, but more drawdown risk

### Spread between vix_low and vix_high

A wider spread (e.g. 15/30) means the 50% defensive zone is larger — smoother transitions, fewer regime flips, lower turnover costs. A tighter spread (e.g. 18/22) creates a narrower buffer and can cause rapid back-and-forth switching if VIX oscillates near the thresholds.

---

## Cost Model

`0.10% exchange fee + 0.05% slippage = 0.15% per position-size unit traded`

Cost is **proportional to the size of the position change**:
- 100% → 50% (change of 0.50 units): costs 0.50 × 0.15% = 0.075%
- 100% → 0% (change of 1.00 unit): costs 1.00 × 0.15% = 0.15%
- 50% → 0% (change of 0.50 units): costs 0.50 × 0.15% = 0.075%

This makes the strategy cost-efficient for partial position adjustments versus full round-trips.

---

## Optimization

**No automatic optimization.** VIX thresholds are set manually via the Streamlit sidebar. The experiment is designed for manual exploration:

- Adjust `vix_low` and `vix_high` to test different regime definitions
- Compare strategy equity curve vs Buy-and-Hold
- Observe how the regime timeline chart (Low/Mid/High zones) aligns with historical drawdowns

The key question: *does reducing exposure during high-VIX periods enough to avoid drawdowns while preserving enough upside during low-VIX periods?*

---

## Key Parameters

| Parameter | Range | Default | Description |
|---|---|---|---|
| `vix_low` | Any | 15.0 | VIX below which position = 100% |
| `vix_high` | Any | 25.0 | VIX at/above which position = 0% |
| Exchange fee | Any % | 0.10% | Per position-unit traded |
| Slippage | Any % | 0.05% | Per position-unit traded |
| IV source | Fixed | ^VIX | Regime signal (not IV proxy here) |

---

## Relevant Files

- [`vix_regime.py`](vix_regime.py) — regime logic, position sizing, backtest engine
