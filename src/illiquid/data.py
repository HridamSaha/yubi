"""Synthetic illiquid-bond market generator.

"True" fair value = PV of annual coupons discounted at
    y = curve(maturity) + credit_spread(rating, sector) + illiquidity_premium.
Observed training label = fair value + heteroskedastic noise whose scale grows
with staleness (days since last trade) and credit risk. The noise structure is
what makes *adaptive* (normalized) conformal intervals worthwhile.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FACE = 100.0
FEATURES = [
    "coupon", "maturity", "rating", "sector",
    "log_issue_size", "days_since_trade", "n_trades_90d",
]
MAT_BOUNDS = (0.25, 40.0)      # years
RATING_BOUNDS = (1, 10)        # 1=AAA ... 10=CCC
COUPON_BOUNDS = (0.0, 20.0)    # % p.a.


def curve(maturity, level_shift: float = 0.0) -> np.ndarray:
    """Nelson-Siegel-like risk-free curve in % (level_shift in % points)."""
    m = np.asarray(maturity, dtype=float)
    return 3.0 + 1.5 * (1 - np.exp(-m / 3.0)) + 0.8 * np.exp(-m / 10.0) + level_shift


def bond_price(coupon, maturity, yld) -> np.ndarray:
    """Annual-pay bond price per 100 face using (1+y)^-T discounting."""
    c = np.asarray(coupon, dtype=float)
    T = np.asarray(maturity, dtype=float)
    y = np.asarray(yld, dtype=float) / 100.0
    v = 1.0 / (1.0 + y)
    annuity = (1.0 - v ** T) / np.where(np.abs(y) < 1e-12, 1e-12, y)
    return c * annuity + FACE * v ** T


def implied_yield(price, coupon, maturity, lo: float = 1e-4, hi: float = 80.0,
                  iters: int = 60) -> np.ndarray:
    """Vectorised bisection: yield (%) such that bond_price(...) == price."""
    price = np.asarray(price, dtype=float)
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        too_high = bond_price(coupon, maturity, m) > price   # price falls as yield rises
        a = np.where(too_high, m, a)
        b = np.where(too_high, b, m)
    return 0.5 * (a + b)


def generate_market(n: int, seed: int, *, rate_shift: float = 0.0,
                    stale_scale: float = 1.0) -> pd.DataFrame:
    """Simulate n bonds. rate_shift / stale_scale create a shifted regime."""
    rng = np.random.default_rng(seed)
    maturity = np.clip(rng.gamma(2.5, 3.0, n), *MAT_BOUNDS)
    rating = np.clip(np.round(rng.normal(5.0, 2.2, n)), *RATING_BOUNDS).astype(int)
    sector = rng.integers(0, 6, n)
    log_issue = rng.normal(5.5, 0.9, n)
    stale = rng.exponential(25.0 * stale_scale, n) * (1 + 0.15 * (rating - 1) / 9)
    n_trades = rng.poisson(np.clip(6.0 / (1 + stale / 20.0), 0.05, None))

    base = curve(maturity, rate_shift)
    spread = 0.25 * np.exp(0.33 * rating) * (1 + 0.1 * np.sin(sector + 1))
    illiq = 0.004 * stale + 0.15 * np.maximum(0, 6.0 - log_issue)
    yld = base + spread + illiq
    coupon = np.clip(base + 0.25 * np.exp(0.33 * rating) + rng.normal(0, 0.8, n),
                     *COUPON_BOUNDS)
    fair = bond_price(coupon, maturity, yld)

    noise_sd = 0.15 + 0.012 * stale + 0.10 * rating + 0.02 * maturity
    price = np.maximum(fair + rng.normal(0, 1, n) * noise_sd, 0.01)
    return pd.DataFrame({
        "coupon": coupon, "maturity": maturity, "rating": rating, "sector": sector,
        "log_issue_size": log_issue, "days_since_trade": stale,
        "n_trades_90d": n_trades, "benchmark": base, "yield_true": yld, "fair_price": fair, "price": price,
    })
