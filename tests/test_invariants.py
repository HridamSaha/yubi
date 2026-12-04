"""Invariant, edge-case and adversarial tests for the valuation engine."""
import math

import numpy as np
import pandas as pd
import pytest

from illiquid.conformal import conformal_quantile
from illiquid.data import bond_price, generate_market, implied_yield
from illiquid.engine import ValuationEngine


@pytest.fixture(scope="module")
def world():
    m = generate_market(9000, seed=11)
    train, cal, test = m.iloc[:4500], m.iloc[4500:6500], m.iloc[6500:]
    return ValuationEngine(seed=3).fit(train, cal), train, cal, test


# ---- finance / math conventions ------------------------------------------
def test_par_bond_prices_at_100():
    for T in (1, 5, 10, 30):
        assert bond_price(5.0, T, 5.0) == pytest.approx(100.0, abs=1e-9)


def test_implied_yield_roundtrip():
    rng = np.random.default_rng(0)
    c, T, y = rng.uniform(1, 9, 200), rng.uniform(0.5, 30, 200), rng.uniform(1, 15, 200)
    assert implied_yield(bond_price(c, T, y), c, T) == pytest.approx(y, abs=1e-6)


def test_conformal_quantile_finite_sample_correction():
    assert conformal_quantile(np.arange(1, 10), 0.2) == 8.0   # ceil(10*0.8)=8
    assert math.isinf(conformal_quantile(np.arange(1, 4), 0.05))  # n too small
    assert math.isinf(conformal_quantile([], 0.1))


# ---- calibration invariants ----------------------------------------------
@pytest.mark.parametrize("alpha", [0.5, 0.2, 0.1])
def test_marginal_coverage_within_tolerance(world, alpha):
    eng, _, _, test = world
    p = eng.predict(test, alpha)
    cov = ((test["price"] >= p["lo"]) & (test["price"] <= p["hi"])).mean()
    assert abs(cov - (1 - alpha)) <= 0.03


def test_fresh_sample_coverage():
    eng_data = generate_market(9000, seed=21)
    eng = ValuationEngine(seed=1).fit(eng_data.iloc[:4500], eng_data.iloc[4500:6500])
    fresh = generate_market(4000, seed=22)
    p = eng.predict(fresh, 0.10)
    cov = ((fresh["price"] >= p["lo"]) & (fresh["price"] <= p["hi"])).mean()
    assert cov >= 0.87


def test_rate_and_staleness_shift_keeps_coverage(world):
    eng, *_ = world
    sh = generate_market(3000, seed=33, rate_shift=1.0, stale_scale=1.8)
    p = eng.predict(sh, 0.10)
    cov = ((sh["price"] >= p["lo"]) & (sh["price"] <= p["hi"])).mean()
    assert cov >= 0.85


def test_intervals_are_nested_in_confidence(world):
    eng, _, _, test = world
    a, b, c = eng.predict(test, 0.5), eng.predict(test, 0.1), eng.predict(test, 0.05)
    assert (a["lo"] >= b["lo"] - 1e-12).all() and (b["lo"] >= c["lo"] - 1e-12).all()
    assert (a["hi"] <= b["hi"] + 1e-12).all() and (b["hi"] <= c["hi"] + 1e-12).all()


def test_intervals_adapt_to_staleness(world):
    eng, _, _, test = world
    p = eng.predict(test, 0.10)
    w = p["hi"] - p["lo"]
    q1, q3 = test["days_since_trade"].quantile([.25, .75])
    assert w[test["days_since_trade"] >= q3].mean() > w[test["days_since_trade"] <= q1].mean()


# ---- structural invariants -----------------------------------------------
def test_ordered_finite_nonnegative(world):
    eng, _, _, test = world
    p = eng.predict(test, 0.05)
    assert np.isfinite(p[["point", "lo", "hi"]].to_numpy()).all()
    assert (p["lo"] <= p["point"]).all() and (p["point"] <= p["hi"]).all()
    assert (p["lo"] >= 0).all()


def test_deterministic_given_seed(world):
    _, train, cal, test = world
    e1 = ValuationEngine(seed=5).fit(train, cal).predict(test.head(200))
    e2 = ValuationEngine(seed=5).fit(train, cal).predict(test.head(200))
    pd.testing.assert_frame_equal(e1, e2)


def test_row_order_and_batching_invariance(world):
    eng, _, _, test = world
    s = test.head(300)
    full = eng.predict(s)
    shuffled = eng.predict(s.sample(frac=1.0, random_state=0)).loc[s.index]
    np.testing.assert_allclose(full.to_numpy(), shuffled.to_numpy(), atol=1e-9)
    single = pd.concat([eng.predict(s.iloc[[i]]) for i in range(10)])
    np.testing.assert_allclose(full.head(10).to_numpy(), single.to_numpy(), atol=1e-9)


def test_price_decreases_when_benchmark_rises(world):
    eng, _, _, test = world
    s = test.head(500).copy()
    base = eng.predict(s)["point"]
    s["benchmark"] += 1.0
    assert (eng.predict(s)["point"] <= base + 1e-9).all()


# ---- edge / adversarial inputs -------------------------------------------
def test_missing_optional_features_still_priced(world):
    eng, _, _, test = world
    s = test.head(100).copy()
    s.loc[s.index[:50], ["rating", "days_since_trade", "log_issue_size"]] = np.nan
    p = eng.predict(s)
    assert np.isfinite(p[["point", "lo", "hi"]].to_numpy()).all()
    assert (p["lo"] <= p["point"]).all() and (p["point"] <= p["hi"]).all()


def test_missing_required_fields_rejected(world):
    eng, _, _, test = world
    s = test.head(5).copy()
    s.loc[s.index[0], "coupon"] = np.nan
    with pytest.raises(ValueError):
        eng.predict(s)
    with pytest.raises(ValueError):
        eng.predict(test.head(5).drop(columns=["benchmark"]))


def test_extreme_and_garbage_values_are_clipped(world):
    eng, _, _, test = world
    s = test.head(6).copy()
    s["maturity"] = [500, 0.0, -3, 1e9, 0.25, 40]
    s["rating"] = [99, -4, 0, 11, 1, 10]
    s["days_since_trade"] = [-5, 1e7, 0, np.inf, 3, 1e3]
    p = eng.predict(s)
    assert np.isfinite(p[["point", "lo", "hi"]].to_numpy()).all()
    assert (p["lo"] <= p["point"]).all() and (p["point"] <= p["hi"]).all()


def test_empty_input_returns_empty(world):
    eng, _, _, test = world
    assert len(eng.predict(test.head(0))) == 0
