import math

import pytest

from pricing import binomial_price, bs_price, greeks, implied_vol, mc_asian_price, mc_price

# Textbook case: S=100, K=100, T=1, r=5%, sigma=20%
BASE = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


def test_black_scholes_textbook_values():
    assert bs_price(**BASE, kind="call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(**BASE, kind="put") == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("K", [60, 90, 100, 110, 150])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(K, q):
    p = dict(BASE, K=K)
    call, put = bs_price(**p, kind="call", q=q), bs_price(**p, kind="put", q=q)
    forward_gap = p["S"] * math.exp(-q * p["T"]) - K * math.exp(-p["r"] * p["T"])
    assert call - put == pytest.approx(forward_gap, abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    g = greeks(**BASE, kind=kind, q=0.01)
    h = 1e-4

    def price(**change):
        return bs_price(**dict(BASE, **change), kind=kind, q=0.01)

    S, T, r, sigma = BASE["S"], BASE["T"], BASE["r"], BASE["sigma"]
    assert g["delta"] == pytest.approx((price(S=S + h) - price(S=S - h)) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((price(S=S + h) - 2 * price() + price(S=S - h)) / h**2, rel=1e-3)
    assert g["vega"] == pytest.approx((price(sigma=sigma + h) - price(sigma=sigma - h)) / (2 * h), rel=1e-6)
    assert g["rho"] == pytest.approx((price(r=r + h) - price(r=r - h)) / (2 * h), rel=1e-6)
    # theta is the change as time passes, i.e. as T shrinks
    assert g["theta"] == pytest.approx(-(price(T=T + h) - price(T=T - h)) / (2 * h), rel=1e-6)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.6, 1.5])
@pytest.mark.parametrize("K", [70, 100, 130])
def test_implied_vol_recovers_the_input(kind, sigma, K):
    p = dict(BASE, K=K, sigma=sigma)
    price = bs_price(**p, kind=kind)
    if price - max(0.0, bs_price(**dict(p, sigma=1e-6), kind=kind)) < 1e-6:
        pytest.skip("price is pure intrinsic value here, so volatility can't be recovered from it")
    found = implied_vol(price, p["S"], K, p["T"], p["r"], kind=kind)
    assert found == pytest.approx(sigma, abs=1e-6)


def test_implied_vol_deep_in_the_money_still_reproduces_the_price():
    # Deep in the money with low volatility, vega is ~0: many sigmas give the same price.
    # The solver must still return one that prices the option correctly.
    price = bs_price(S=100, K=70, T=1, r=0.05, sigma=0.05)
    found = implied_vol(price, 100, 70, 1, 0.05)
    assert bs_price(S=100, K=70, T=1, r=0.05, sigma=found) == pytest.approx(price, abs=1e-8)


def test_implied_vol_rejects_arbitrage_prices():
    with pytest.raises(ValueError):
        implied_vol(150.0, 100, 100, 1, 0.05)  # a call can't cost more than the stock


@pytest.mark.parametrize("kind", ["call", "put"])
def test_binomial_converges_to_black_scholes(kind):
    exact = bs_price(**BASE, kind=kind, q=0.02)
    assert binomial_price(**BASE, kind=kind, q=0.02, steps=2000) == pytest.approx(exact, abs=5e-3)


def test_american_put_is_worth_more_than_european():
    european = binomial_price(**BASE, kind="put", steps=1000)
    american = binomial_price(**BASE, kind="put", steps=1000, american=True)
    assert american > european + 0.2
    # Reference value for these inputs is about 6.09
    assert american == pytest.approx(6.09, abs=0.01)


def test_american_call_without_dividends_is_never_exercised_early():
    european = binomial_price(**BASE, kind="call", steps=1000)
    american = binomial_price(**BASE, kind="call", steps=1000, american=True)
    assert american == pytest.approx(european, abs=1e-12)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("antithetic", [True, False])
def test_monte_carlo_is_within_its_confidence_interval(kind, antithetic):
    exact = bs_price(**BASE, kind=kind)
    result = mc_price(**BASE, kind=kind, n_paths=200_000, antithetic=antithetic, seed=7)
    assert abs(result.price - exact) < 4 * result.std_error


def test_antithetic_variates_reduce_the_error():
    plain = mc_price(**BASE, n_paths=100_000, antithetic=False, seed=1)
    anti = mc_price(**BASE, n_paths=100_000, antithetic=True, seed=1)
    assert anti.std_error < plain.std_error


def test_asian_call_is_cheaper_than_european():
    # Averaging lowers volatility, so the Asian option is worth less.
    asian = mc_asian_price(**BASE, n_paths=40_000, n_steps=100, seed=3)
    assert 5.0 < asian.price < bs_price(**BASE)


@pytest.mark.parametrize("bad", [dict(S=-1), dict(K=0), dict(T=0), dict(sigma=0)])
def test_invalid_inputs_raise(bad):
    with pytest.raises(ValueError):
        bs_price(**dict(BASE, **bad))
