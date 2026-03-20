# Covered Call Strategy

## What It Does

A classic **buy-write** strategy: continuously hold 1 unit of the underlying while selling a monthly call option against it. The goal is to generate premium income on top of the underlying's returns, at the cost of capping upside when the call is exercised.

---

## Trading Logic

### Entry — 1st trading day of each month

- Fetches current spot price and VIX (used as implied volatility proxy, divided by 100)
- Uses **Black-Scholes** to find the strike `K` where call delta equals the target (default **0.30**):
  ```
  K = S × exp((r + σ²/2) × T − N⁻¹(target_delta) × σ × √T)
  ```
- Prices the call using Black-Scholes, collects premium net of fees and slippage
- Sets expiry to the first trading day on/after `entry_date + DTE` (default **30 days**)
- Skips the month if VIX data is missing or invalid

### Exit — on expiry date

| Outcome | Condition | Result |
|---|---|---|
| **Expired worthless** | close ≤ strike | Keep full premium; continue holding underlying |
| **Exercised** | close > strike | Shares called away at strike; immediately re-buy at market; upside capped |

Option P&L is injected as a lump sum on the expiry day, on top of the daily underlying return.

### Equity Curve Mechanics

```
cc_daily = underlying_return + option_adjustment
cc_equity = (1 + cc_daily).cumprod()
```

- Every day: captures full underlying daily return
- On expiry (expired): `+ premium / entry_price`
- On expiry (exercised): `+ (strike − entry_price) / entry_price + premium / entry_price − exercise_cost`

---

## Parameter Sensitivity

### Call Delta (0.10 – 0.50, default 0.30)

Delta ≈ probability the option gets exercised (shares called away).

**Low delta (e.g. 0.10):**
- Strike set far out-of-the-money — needs a large rally to be hit
- Cheaper option → less premium collected
- Shares rarely called away → captures most of the underlying's upside
- Behaves almost like Buy-and-Hold with a small income boost

**High delta (e.g. 0.50):**
- Strike set at-the-money — any rally gets capped
- More expensive option → more premium collected
- Shares frequently called away → misses big up-moves
- Consistent income, but lags badly in a bull market

### Days to Expiration — DTE (14 – 45, default 30)

**Low DTE (e.g. 14 days):**
- Shorter cycles → rolls more frequently (~26x/year)
- Each individual premium is smaller, but collected more often
- More responsive to changing market conditions

**High DTE (e.g. 45 days):**
- Fewer rolls per year (~8x)
- Each premium is larger (more time value baked in)
- Locked in longer — no ability to re-strike if market moves against you before expiry

---

## Cost Model

`0.10% exchange fee + 0.05% slippage = 0.15% per action`

Applied at:
1. **Option open** (sell call): `premium × (1 − 0.0015)`
2. **Option exercise** (underlying re-purchase): additional 0.15% deducted on re-buy

Exercised cycles incur costs twice; expired cycles only once.

---

## Optimization

**No automatic optimization.** Parameters are set manually via the Streamlit sidebar and held constant throughout the backtest. The experiment is designed for manual exploration:

- Adjust delta and DTE in the UI
- Compare Covered Call vs Buy-and-Hold equity curves side by side
- Observe how premium income trades off against upside capture across different market regimes

The central question: *does the premium collected compensate for the upside given up?* The answer depends on whether the backtest period was trending (bull market favors Buy-and-Hold) or choppy/sideways (favors Covered Call).

---

## Key Parameters

| Parameter | Range | Default | Description |
|---|---|---|---|
| Ticker | Any Yahoo Finance symbol | ^GSPC | Underlying to trade |
| Call delta (Δ) | 0.10 – 0.50 | 0.30 | OTM call delta; ~30% exercise probability |
| DTE | 14 – 45 days | 30 | Calendar days per cycle |
| Exchange fee | Any % | 0.10% | Per option-leg action |
| Slippage | Any % | 0.05% | Per option-leg action |
| Risk-free rate | Fixed | 0.0 | Black-Scholes discounting |
| IV source | Fixed | ^VIX / 100 | Annualized implied volatility proxy |
| Entry frequency | Fixed | 1st trading day of month | Monthly rollover |

---

## Relevant Files

- [`covered_call.py`](covered_call.py) — core backtest engine (entry/expiry logic, equity curve)
- [`../utils/black_scholes.py`](../utils/black_scholes.py) — option pricing and delta-to-strike mapping
