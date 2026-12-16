"""Black-Scholes prices, Greeks and implied volatility for European options.

Notation used throughout the package:
    S      spot price          K      strike
    T      years to expiry     r      risk-free rate (continuous)
    sigma  volatility          q      dividend yield (continuous)
    kind   "call" or "put"
"""
from __future__ import annotations

import math


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _check(S, K, T, sigma, kind):
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive")
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")


def _d1_d2(S, K, T, r, sigma, q):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return d1, d1 - sigma * math.sqrt(T)


def bs_price(S, K, T, r, sigma, kind="call", q=0.0) -> float:
    """Closed-form Black-Scholes price."""
    _check(S, K, T, sigma, kind)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_S, disc_K = S * math.exp(-q * T), K * math.exp(-r * T)
    if kind == "call":
        return disc_S * norm_cdf(d1) - disc_K * norm_cdf(d2)
    return disc_K * norm_cdf(-d2) - disc_S * norm_cdf(-d1)


def greeks(S, K, T, r, sigma, kind="call", q=0.0) -> dict[str, float]:
    """Analytic Greeks.

    vega and rho are per 1.00 change (multiply by 0.01 for "per 1%");
    theta is per year (divide by 365 for "per day").
    """
    _check(S, K, T, sigma, kind)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    sqrt_T = math.sqrt(T)
    eq, er = math.exp(-q * T), math.exp(-r * T)

    gamma = eq * norm_pdf(d1) / (S * sigma * sqrt_T)
    vega = S * eq * norm_pdf(d1) * sqrt_T
    common_theta = -S * eq * norm_pdf(d1) * sigma / (2 * sqrt_T)

    if kind == "call":
        delta = eq * norm_cdf(d1)
        theta = common_theta - r * K * er * norm_cdf(d2) + q * S * eq * norm_cdf(d1)
        rho = K * T * er * norm_cdf(d2)
    else:
        delta = eq * (norm_cdf(d1) - 1)
        theta = common_theta + r * K * er * norm_cdf(-d2) - q * S * eq * norm_cdf(-d1)
        rho = -K * T * er * norm_cdf(-d2)

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(price, S, K, T, r, kind="call", q=0.0, tol=1e-10, max_iter=100) -> float:
    """Volatility that makes the Black-Scholes price equal `price`.

    Newton's method (using vega), falling back to bisection whenever a Newton step
    would leave the bracket. Bisection always converges because price rises with sigma.
    """
    _check(S, K, T, 0.2, kind)
    lower = max(0.0, S * math.exp(-q * T) - K * math.exp(-r * T)) if kind == "call" \
        else max(0.0, K * math.exp(-r * T) - S * math.exp(-q * T))
    upper = S * math.exp(-q * T) if kind == "call" else K * math.exp(-r * T)
    if not lower - tol <= price < upper:  # a price at intrinsic value (within tol) is allowed
        raise ValueError(f"price {price} is outside the no-arbitrage range ({lower:.6g}, {upper:.6g})")

    lo, hi, sigma = 1e-6, 10.0, 0.2
    for _ in range(max_iter):
        diff = bs_price(S, K, T, r, sigma, kind, q) - price
        if abs(diff) < tol:
            return sigma
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        vega = greeks(S, K, T, r, sigma, kind, q)["vega"]
        step = sigma - diff / vega if vega > 1e-12 else None
        sigma = step if step is not None and lo < step < hi else 0.5 * (lo + hi)
    return sigma
