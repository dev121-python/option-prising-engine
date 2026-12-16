"""Cox-Ross-Rubinstein binomial tree for European and American options."""
from __future__ import annotations

import numpy as np


def binomial_price(S, K, T, r, sigma, kind="call", q=0.0, steps=500, american=False) -> float:
    """Price an option on a CRR tree with `steps` time steps.

    Each step the price moves up by u = exp(sigma*sqrt(dt)) or down by d = 1/u, with
    risk-neutral probability p = (exp((r-q)dt) - d) / (u - d). The option is valued at
    expiry and then discounted back one step at a time. For American options, each node
    takes the larger of holding on and exercising now.
    """
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if steps < 1:
        raise ValueError("steps must be at least 1")

    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError("risk-neutral probability outside (0, 1): use more steps")
    discount = np.exp(-r * dt)
    sign = 1.0 if kind == "call" else -1.0

    # Prices at expiry: S * u^(steps - j) * d^j for j = 0..steps (j = number of down moves).
    j = np.arange(steps + 1)
    prices = S * u ** (steps - j) * d**j
    values = np.maximum(sign * (prices - K), 0.0)

    for step in range(steps - 1, -1, -1):
        values = discount * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            prices = prices[:-1] * d  # move the price grid back one step: S * u^(step-j) * d^j
            values = np.maximum(values, sign * (prices - K))
    return float(values[0])
