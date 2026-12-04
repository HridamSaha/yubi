"""ValuationEngine.

Models the *credit/illiquidity spread over the live benchmark curve* with a GBM,
then converts to price with the deterministic bond formula. This lets the model
extrapolate to unseen rate regimes (a price-space GBM cannot). Uncertainty is
normalized split-conformal in price space with a learned, heteroskedastic scale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from .conformal import NormalizedConformal
from .data import (COUPON_BOUNDS, FEATURES, MAT_BOUNDS, RATING_BOUNDS,
                   bond_price, implied_yield)

MIN_YIELD = 1e-3   # % floor so prices stay finite


def sanitize(df: pd.DataFrame) -> pd.DataFrame:
    """Validate + clip inputs to supported ranges. NaNs stay NaN (handled by
    HistGradientBoosting); missing columns raise."""
    missing = [c for c in FEATURES + ["benchmark"] if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    X = df[FEATURES + ["benchmark"]].astype(float).copy()
    X["maturity"] = X["maturity"].clip(*MAT_BOUNDS)
    X["rating"] = X["rating"].clip(*RATING_BOUNDS)
    X["coupon"] = X["coupon"].clip(*COUPON_BOUNDS)
    X["days_since_trade"] = X["days_since_trade"].clip(lower=0)
    X["n_trades_90d"] = X["n_trades_90d"].clip(lower=0)
    X = X.replace([np.inf, -np.inf], np.nan)
    if X["benchmark"].isna().any() or X["coupon"].isna().any() or X["maturity"].isna().any():
        raise ValueError("coupon, maturity and benchmark are required (no NaN)")
    return X


def _gbm(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=24,
        min_samples_leaf=20, l2_regularization=1.0, random_state=seed)


def _to_price(X: pd.DataFrame, spread: np.ndarray) -> np.ndarray:
    y = np.maximum(X["benchmark"].to_numpy() + spread, MIN_YIELD)
    return bond_price(X["coupon"].to_numpy(), X["maturity"].to_numpy(), y)


class ValuationEngine:
    """fit(train, cal) -> predict(df, alpha) -> point, lo, hi, sigma."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.mu = _gbm(seed)       # spread model
        self.sigma = _gbm(seed)    # price-residual scale model
        self.conf = NormalizedConformal()

    def _feat(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[FEATURES]

    def fit(self, train: pd.DataFrame, cal: pd.DataFrame) -> "ValuationEngine":
        Xtr = sanitize(train)
        ytr = train["price"].to_numpy()
        spread = implied_yield(ytr, Xtr["coupon"], Xtr["maturity"]) - Xtr["benchmark"].to_numpy()
        self.mu.fit(self._feat(Xtr), spread)
        # scale model on out-of-fold price |residuals| (avoids in-sample shrinkage)
        oof = cross_val_predict(_gbm(self.seed), self._feat(Xtr), spread,
                                cv=KFold(5, shuffle=True, random_state=self.seed))
        self.sigma.fit(self._feat(Xtr), np.abs(ytr - _to_price(Xtr, oof)))
        # conformal calibration on data used by NEITHER model
        Xc = sanitize(cal)
        self.conf.fit(cal["price"].to_numpy(), self._point(Xc), self._sigma(Xc))
        return self

    def _point(self, X: pd.DataFrame) -> np.ndarray:
        return _to_price(X, self.mu.predict(self._feat(X)))

    def _sigma(self, X: pd.DataFrame) -> np.ndarray:
        return np.maximum(self.sigma.predict(self._feat(X)), 1e-3)

    def _compute_outputs(self, df: pd.DataFrame, alpha: float) -> pd.DataFrame:
        X = sanitize(df)
        cols = ["point", "lo", "hi", "sigma", "spread", "yield_hat", "conformal_q"]
        if len(X) == 0:
            return pd.DataFrame(columns=cols, dtype=float, index=df.index)
        spread = self.mu.predict(self._feat(X))
        yield_hat = np.maximum(X["benchmark"].to_numpy() + spread, MIN_YIELD)
        mu = bond_price(X["coupon"].to_numpy(), X["maturity"].to_numpy(), yield_hat)
        sig = self._sigma(X)
        q = self.conf.quantile(alpha)
        lo, hi = mu - q * sig, mu + q * sig
        lo = np.maximum(lo, 0.0)          # prices are non-negative
        mu = np.clip(mu, lo, hi)          # guarantees lo <= point <= hi
        return pd.DataFrame(
            {
                "point": mu,
                "lo": lo,
                "hi": hi,
                "sigma": sig,
                "spread": spread,
                "yield_hat": yield_hat,
                "conformal_q": np.full(len(X), q, dtype=float),
            },
            index=df.index,
        )

    def predict(self, df: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        """Predict point price, calibrated [lo, hi] interval, and scale sigma."""
        return self._compute_outputs(df, alpha)[["point", "lo", "hi", "sigma"]]

    def predict_detailed(self, df: pd.DataFrame, alpha: float = 0.10) -> pd.DataFrame:
        """Predict price, interval, scale, plus spread, implied yield, and quantile q."""
        return self._compute_outputs(df, alpha)
