"""Normalized split-conformal prediction (Lei et al. 2018; Papadopoulos 2002).

Score s_i = |y_i - mu(x_i)| / sigma(x_i) on a held-out calibration set.
q = the ceil((n+1)(1-alpha))/n empirical quantile of scores.
Interval = mu(x) +/- q * sigma(x).
Marginal coverage >= 1-alpha holds for exchangeable data, finite-sample.
"""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores, alpha: float) -> float:
    """Finite-sample-corrected quantile. Returns +inf if n too small."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    return float(s[k - 1])


class NormalizedConformal:
    def __init__(self, sigma_floor: float = 1e-3):
        self.sigma_floor = sigma_floor
        self.scores_ = None

    def fit(self, y, mu, sigma) -> "NormalizedConformal":
        sigma = np.maximum(np.asarray(sigma, dtype=float), self.sigma_floor)
        self.scores_ = np.abs(np.asarray(y, float) - np.asarray(mu, float)) / sigma
        return self

    def quantile(self, alpha: float) -> float:
        """Return finite-sample conformal quantile q for miscoverage level alpha."""
        if self.scores_ is None:
            raise RuntimeError("fit() first")
        return conformal_quantile(self.scores_, alpha)

    def interval(self, mu, sigma, alpha: float):
        q = self.quantile(alpha)
        sigma = np.maximum(np.asarray(sigma, dtype=float), self.sigma_floor)
        mu = np.asarray(mu, dtype=float)
        return mu - q * sigma, mu + q * sigma
