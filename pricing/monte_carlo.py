"""Monte Carlo pricing under geometric Brownian motion.

Under the risk-neutral measure the stock follows
    S_T = S * exp((r - q - sigma^2/2) T + sigma sqrt(T) Z),   Z ~ N(0, 1)
and an option's price is the discounted average payoff.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MCResult:
    price: float
    std_error: float

    @property
    def ci95(self) -> tuple[float, float]:
        return self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error


def _payoff(prices, K, kind):
    if kind == "call":
        return np.maximum(prices - K, 0.0)
    if kind == "put":
        return np.maximum(K - prices, 0.0)
    raise ValueError("kind must be 'call' or 'put'")


def mc_price(S, K, T, r, sigma, kind="call", q=0.0, n_paths=100_000, antithetic=True, seed=None) -> MCResult:
    """European option by simulating the final price only (one step is exact for GBM).

    With antithetic=True every draw Z is paired with -Z. The pair's average payoff is
    one sample, which cancels much of the noise for the same amount of work.
    """
    rng = np.random.default_rng(seed)
    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)
    discount = np.exp(-r * T)

    if antithetic:
        z = rng.standard_normal(n_paths // 2)
        samples = 0.5 * (_payoff(S * np.exp(drift + vol * z), K, kind)
                         + _payoff(S * np.exp(drift - vol * z), K, kind))
    else:
        z = rng.standard_normal(n_paths)
        samples = _payoff(S * np.exp(drift + vol * z), K, kind)

    samples = discount * samples
    return MCResult(float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(len(samples))))


def simulate_paths(S, T, r, sigma, q=0.0, n_paths=10_000, n_steps=252, seed=None) -> np.ndarray:
    """GBM price paths, shape (n_paths, n_steps + 1), starting at S."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    increments = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    return S * np.exp(log_paths)


def mc_asian_price(S, K, T, r, sigma, kind="call", q=0.0, n_paths=50_000, n_steps=252, seed=None) -> MCResult:
    """Arithmetic-average Asian option: the payoff uses the average price over the path.

    There is no closed-form price for this one, which is exactly where Monte Carlo is useful.
    """
    paths = simulate_paths(S, T, r, sigma, q, n_paths, n_steps, seed)
    average = paths[:, 1:].mean(axis=1)
    samples = np.exp(-r * T) * _payoff(average, K, kind)
    return MCResult(float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(n_paths)))
