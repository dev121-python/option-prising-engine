# Option Pricing Engine

European and American option pricing in Python and NumPy, three ways: the Black-Scholes formula,
a binomial tree, and Monte Carlo simulation. Each method is checked against the others.

It started from first principles: simulating random walks and Brownian motion (`brownian/`) to see where the
`σ√T` in Black-Scholes comes from.

![Binomial and Monte Carlo convergence](examples/convergence.png)

## What it does

| Method | File | Prices | Notes |
|---|---|---|---|
| **Black-Scholes** | `pricing/black_scholes.py` | European calls and puts | Closed form, plus all five Greeks and implied volatility |
| **Binomial tree** (Cox-Ross-Rubinstein) | `pricing/binomial.py` | European and **American** | Backward induction, vectorised with NumPy |
| **Monte Carlo** | `pricing/monte_carlo.py` | European, and **Asian** (average-price) options | Standard error and 95% interval on every price; antithetic variates |

All prices support a continuous dividend yield `q`.

## Quick start

```bash
pip install -r requirements.txt
```

```python
from pricing import bs_price, greeks, implied_vol, binomial_price, mc_price, mc_asian_price

# S=100, K=100, 1 year, r=5%, σ=20%
bs_price(100, 100, 1, 0.05, 0.2)                               # 10.4506
bs_price(100, 100, 1, 0.05, 0.2, kind="put")                    # 5.5735
greeks(100, 100, 1, 0.05, 0.2)                                  # delta 0.637, gamma 0.019, ...
implied_vol(12.0, 100, 100, 1, 0.05)                            # 0.2411

binomial_price(100, 100, 1, 0.05, 0.2, kind="put", steps=1000, american=True)  # 6.0896

mc_price(100, 100, 1, 0.05, 0.2, n_paths=1_000_000, seed=1)     # 10.428 ± 0.010 (std error)
mc_asian_price(100, 100, 1, 0.05, 0.2, n_paths=200_000, seed=1) # 5.805 ± 0.018
```

## Results worth knowing

- **The American put is worth more than the European put:** 6.090 vs 5.573 for the inputs above. Being able to
  exercise early is worth about 0.52. For a call with no dividends the two prices are identical, because
  exercising early never pays. A test checks both.
- **The binomial tree zig-zags.** Odd and even step counts approach the Black-Scholes price from opposite sides
  (left chart). With 1,000 steps it is within 0.002.
- **Monte Carlo error shrinks like 1/√N** (right chart, a straight line of slope −½ on log-log axes). To get one
  more correct digit you need 100× as many paths.
- **Antithetic variates** pair every random draw `Z` with `−Z`. For the same number of paths this cuts the
  standard error by about 1.4×, which is as good as simulating twice as many paths.
- **Asian options have no simple closed form**, which is exactly where Monte Carlo earns its place. Averaging the
  price over the year lowers the effective volatility, so the Asian call (5.80) is much cheaper than the
  European one (10.45).

## How each method works

**Black-Scholes.** Under the risk-neutral measure the stock follows geometric Brownian motion, and the call price is
`S·e^(−qT)·N(d1) − K·e^(−rT)·N(d2)`. The Greeks are its analytic derivatives. Implied volatility runs the formula
backwards using Newton's method with vega as the slope, falling back to bisection whenever a Newton step would leave
the bracket. Because the price always rises with volatility, the bisection always converges.

**Binomial tree.** Each time step the price moves up by `u = e^(σ√Δt)` or down by `d = 1/u`, with risk-neutral
probability `p = (e^((r−q)Δt) − d) / (u − d)`. The option is valued at expiry, then discounted back one step at a
time. For an American option, every node takes the larger of holding on and exercising now.

**Monte Carlo.** For European options only the final price matters, and for geometric Brownian motion it can be
sampled exactly in one step: `S_T = S·exp((r − q − σ²/2)T + σ√T·Z)`. The price is the discounted average payoff,
reported with its standard error. Asian options need the whole path, simulated in 252 daily steps.

## Tests

```bash
python -m pytest
```

51 tests check the methods against each other and against known values:
- Black-Scholes matches the textbook values (10.4506 / 5.5735) and satisfies put-call parity for many strikes,
  with and without dividends.
- Every Greek matches a finite-difference estimate of the price's derivative.
- Implied volatility recovers the volatility that generated a price, from 5% to 150% vol.
- The binomial tree converges to Black-Scholes, and the American put matches its reference value (≈ 6.09).
- Monte Carlo lands within its own confidence interval, and antithetic variates really do lower the error.

## Project layout

```
pricing/
  black_scholes.py   closed-form prices, Greeks, implied volatility
  binomial.py        CRR tree, European and American
  monte_carlo.py     GBM simulation, European and Asian options, standard errors
brownian/
  random_walk.py          random walk → Brownian motion, checks E[S_n²] = n and Var(W_T) = T
  quadratic_variation.py  sum of squared increments → T as the step shrinks
examples/
  convergence.py     makes the chart above
tests/
```

## Next steps

- Greeks from the binomial tree and from Monte Carlo (pathwise and finite-difference)
- Control variates: use the geometric Asian option, which has a closed form, to reduce the arithmetic Asian's error
- Least-squares Monte Carlo (Longstaff-Schwartz) for American options
- Fit an implied volatility smile to real option-chain data
