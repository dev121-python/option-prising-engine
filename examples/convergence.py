"""Plot how the binomial tree and Monte Carlo converge to the Black-Scholes price.

Run from the repo root:  python examples/convergence.py
Saves examples/convergence.png
"""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pricing import binomial_price, bs_price, mc_price  # noqa: E402

S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
exact = bs_price(S, K, T, r, sigma)

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False,
})
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

# Binomial tree: price vs number of steps. Odd and even step counts approach the
# exact price from opposite sides, so they are drawn as two lines.
for parity, color, name in [(1, ORANGE, "odd"), (0, BLUE, "even")]:
    steps = np.arange(10 + parity, 401, 2)
    tree = [binomial_price(S, K, T, r, sigma, steps=int(n)) for n in steps]
    left.plot(steps, tree, color=color, lw=2)
    i = np.searchsorted(steps, 40)
    left.text(steps[i] + 8, tree[i], f"{name} number of steps", color=TEXT,
              va="bottom" if parity else "top")
left.hlines(exact, 0, 402, color=TEXT, lw=1, ls="--")
left.text(408, exact, f"Black-Scholes\n{exact:.4f}", ha="left", va="center", color=TEXT)
left.set_title("Binomial tree: price vs steps", loc="left", color=TEXT, fontweight="bold")
left.set_xlabel("Time steps in the tree")
left.set_ylabel("Call price")
left.set_xlim(0, 480)
left.grid(axis="y", color=GRID)

# Monte Carlo: size of the 95% error bar vs number of paths (log-log)
paths = np.unique(np.logspace(3, 6.3, 12).astype(int))
for antithetic, color, name in [(False, ORANGE, "plain"), (True, BLUE, "antithetic")]:
    half = [1.96 * mc_price(S, K, T, r, sigma, n_paths=int(n), antithetic=antithetic, seed=11).std_error
            for n in paths]
    right.plot(paths, half, color=color, lw=2, marker="o", ms=5)
    right.text(paths[-1] * 1.25, half[-1], name, color=TEXT, va="center")
right.set_xscale("log")
right.set_yscale("log")
right.set_xlim(paths[0] / 1.5, paths[-1] * 6)
right.set_title("Monte Carlo: error shrinks like 1/√N", loc="left", color=TEXT, fontweight="bold")
right.set_xlabel("Simulated paths (log scale)")
right.set_ylabel("± 95% error in price (log scale)")
right.grid(axis="y", color=GRID, which="major")

fig.suptitle("European call, S = K = 100, T = 1 year, r = 5%, σ = 20%", x=0.01, ha="left", color=MUTED)
fig.tight_layout()
out = Path(__file__).with_suffix(".png")
fig.savefig(out, dpi=150)
print(f"saved {out}")
