"""
Black-Scholes option pricing utilities.

All functions use the standard European closed-form model.
VIX / 100 is used as the annualised implied-volatility proxy throughout
the covered call strategy.

Conventions
-----------
S     : current underlying price
K     : strike price
T     : time to expiry in years  (e.g. 30 / 365)
r     : risk-free rate            (default 0.0)
sigma : annualised volatility     (e.g. 0.18 for 18% IV)
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Black-Scholes price of a European call option.

    Returns intrinsic value max(S-K, 0) when T<=0 or sigma<=0.
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return max(S - K, 0.0)

    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return float(S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2))


def call_delta(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Delta of a European call option = N(d1).

    Returns 1.0 if deep ITM at expiry, 0.0 if T<=0 or sigma<=0.
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 1.0 if S > K else 0.0

    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return float(norm.cdf(d1))


def put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Black-Scholes price of a European put option via put-call parity.

    put = call - S + K * exp(-r*T)
    Returns intrinsic value max(K-S, 0) when T<=0 or sigma<=0.
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return max(K - S, 0.0)
    return call_price(S, K, T, r, sigma) - S + K * math.exp(-r * T)


def find_delta_strike(
    S: float, T: float, r: float, sigma: float, target_delta: float
) -> float:
    """
    Closed-form strike K such that call_delta(S, K, T, r, sigma) == target_delta.

    Derivation: call_delta = N(d1) = target_delta
      => d1 = N_inv(target_delta)
      => ln(K/S) = (r + sigma^2/2)*T - N_inv(target_delta)*sigma*sqrt(T)
      => K = S * exp((r + sigma^2/2)*T - N_inv(target_delta)*sigma*sqrt(T))

    Falls back to S (ATM) when T<=0 or sigma<=0.
    """
    if T <= 0 or sigma <= 0:
        return S

    target_delta = float(np.clip(target_delta, 1e-6, 1 - 1e-6))
    z = float(norm.ppf(target_delta))                          # N⁻¹(target_delta)
    log_ratio = (r + 0.5 * sigma**2) * T - z * sigma * math.sqrt(T)
    return float(S * math.exp(log_ratio))
