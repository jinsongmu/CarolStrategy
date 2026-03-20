# Iron Condor Strategy

## What It Does

A **monthly premium-selling** strategy that enters a synthetic iron condor on the first trading day of each month. An iron condor profits when the underlying stays within a defined range (between the short strikes) — it collects premium from both sides (calls and puts) while limiting risk with long wings.

Unlike the covered call, this strategy has **no underlying exposure** — it is purely an options income play.

---

## Structure of One Cycle

```
Short OTM call  (call_delta_target, e.g. 0.20 delta)
Long OTM call   (short_call_strike + wing_width)         ← caps upside loss
Short OTM put   (put_delta_target, e.g. 0.20 delta)
Long OTM put    (short_put_strike − wing_width)          ← caps downside loss
```

- Net credit = (short call + short put premiums) − (long call + long put premiums)
- Max profit = net credit received (if underlying stays between short strikes at expiry)
- Max loss = wing_width − net credit (capped by the long wings)

All legs are priced via **Black-Scholes** using ^VIX / 100 as the implied volatility proxy.

---

## Trading Logic

### Entry — 1st trading day of each month

1. Fetch current spot price and VIX
2. Use Black-Scholes to find short call strike at `call_delta_target` (default **0.20**)
3. Add `wing_width` (default **50 points**) to get the long call strike
4. Use Black-Scholes to find short put strike at `put_delta_target` (default **0.20** absolute delta, found via `1 − put_delta_target` in call-delta space)
5. Subtract `wing_width` to get the long put strike
6. Price all 4 legs, compute net credit after open costs
7. Skip if net credit ≤ 0 (degenerate case)
8. Set expiry to first trading day on/after `entry_date + DTE` (default **30 days**)

### Exit — whichever comes first

| Exit Trigger | Condition | Reason |
|---|---|---|
| **Take profit** | Current P&L ≥ 50% of initial credit | Lock in gain early; reduce gamma risk near expiry |
| **Stop loss** | Current IC value ≥ 2× initial credit | Loss = 2× premium received; cut before max loss |
| **Expiry** | Date ≥ expiry date | Hold to expiration if neither target hit |

The position is marked-to-market daily using Black-Scholes to check take-profit and stop-loss conditions.

---

## Parameter Sensitivity

### Call / Put Delta Target (default 0.20)

**Low delta (e.g. 0.10):**
- Short strikes placed further out-of-the-money
- Wider profit zone → higher probability of expiring worthless
- Less premium collected per cycle
- Strategy profits as long as the market doesn't make extreme moves

**High delta (e.g. 0.30):**
- Short strikes placed closer to the money
- Narrower profit zone → more premium, but more frequent breaches
- Better income in low-volatility, sideways markets; worse in trending markets

### Wing Width (default 50 points)

**Narrow wings (e.g. 20 points):**
- Lower max loss per cycle
- Less premium collected (long wings eat more of the short premium)
- Useful for tighter risk control

**Wide wings (e.g. 100 points):**
- Higher max loss, but more net credit collected
- Long wings provide less relative protection
- Better in calm markets where breach of short strikes is unlikely

### DTE — Days to Expiration (default 30)

**Short DTE (e.g. 14 days):**
- Faster time decay (theta); collect premium over shorter period
- Less time for the underlying to move against you (lower risk per cycle)
- More frequent rolls (~26x/year)

**Long DTE (e.g. 45 days):**
- Higher absolute premium per cycle
- More time exposure — underlying has longer to breach short strikes
- Fewer rolls per year (~8x)

### Profit Target (default 50%)

**Lower target (e.g. 25%):**
- Exits faster; less time in the trade, less risk exposure
- Lower income per cycle but faster capital recycling

**Higher target (e.g. 75%):**
- Stays in trade longer to capture more premium
- More gamma risk near expiry; larger potential loss if market moves late

### Loss Limit (default 2×)

**Tighter (e.g. 1.5×):**
- Cuts losses earlier; smaller max loss per cycle
- More frequent stop-outs, potentially missing recoveries

**Looser (e.g. 3×):**
- Gives more room to recover before stopping out
- Risk of larger single-cycle losses

---

## Cost Model

`0.10% exchange fee + 0.05% slippage = 0.15% per option-leg action`

Applied on **4 legs at open and 4 legs at close**:
- Open cost: `0.15% × 4 legs`
- Close cost: `0.15% × 4 legs`
- Iron condors are significantly more expensive per cycle than single-leg strategies due to 4 legs

---

## Optimization

**No automatic optimization.** All parameters are set manually via the Streamlit sidebar. The experiment is designed for manual exploration:

- Adjust delta targets, wing width, DTE, profit target, and loss limit
- Compare Iron Condor equity curve vs Buy-and-Hold
- Review the trade log for win rate, exit reason breakdown, and per-cycle P&L

The key question: *does the premium collected from both sides, with early profit-taking and stop-losses, produce better risk-adjusted returns than holding the underlying?*

---

## Key Parameters

| Parameter | Range | Default | Description |
|---|---|---|---|
| `call_delta_target` | 0.10 – 0.40 | 0.20 | Short call delta (OTM level) |
| `put_delta_target` | 0.10 – 0.40 | 0.20 | Short put delta (absolute, OTM) |
| `wing_width` | Any | 50 points | Distance from short to long strike |
| `profit_target` | 0.25 – 0.75 | 0.50 | Close at this fraction of max credit |
| `loss_limit` | 1.5 – 3.0 | 2.0× | Stop out when loss = this × credit |
| DTE | 14 – 45 days | 30 | Calendar days per cycle |
| Exchange fee | Any % | 0.10% | Per option-leg action |
| Slippage | Any % | 0.05% | Per option-leg action |
| IV source | Fixed | ^VIX / 100 | Implied volatility proxy |

---

## Relevant Files

- [`iron_condor.py`](iron_condor.py) — 4-leg position construction, daily MTM, exit logic, backtest engine
- [`../utils/black_scholes.py`](../utils/black_scholes.py) — option pricing for all legs
