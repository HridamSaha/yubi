"""End-to-end benchmark: train, calibrate, evaluate, write results/metrics.json."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

from .baseline import ComparableBaseline
from .conformal import NormalizedConformal
from .data import generate_market
from .engine import ValuationEngine, sanitize

SEED = 7
ALPHAS = [0.5, 0.3, 0.2, 0.1, 0.05]


def split(df):
    n = len(df)
    a, b = int(n * 0.5), int(n * 0.7)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def cover(df, pred):
    return float(((df["price"] >= pred["lo"]) & (df["price"] <= pred["hi"])).mean())


def evaluate_engine(train, cal, test, eng: ValuationEngine, base: ComparableBaseline,
                    *, include_perf: bool = True, t0: float | None = None) -> dict:
    """Compute accuracy, calibration curve, staleness-quartile, shift, and perf metrics."""
    start = time.time() if t0 is None else t0
    shifted = generate_market(4000, seed=SEED + 1, rate_shift=1.0, stale_scale=1.8)

    y = test["price"].to_numpy()
    p = eng.predict(test, 0.10)
    res = {
        "n_train": len(train), "n_cal": len(cal), "n_test": len(test),
        "baseline": {"mae": float(np.mean(np.abs(y - base.predict(test)))),
                     "rmse": float(np.sqrt(np.mean((y - base.predict(test)) ** 2)))},
        "gbm": {"mae": float(np.mean(np.abs(y - p["point"]))),
                "rmse": float(np.sqrt(np.mean((y - p["point"]) ** 2)))},
        "calibration": {},
    }

    for a in ALPHAS:
        pa = eng.predict(test, a)
        res["calibration"][f"{1 - a:.2f}"] = {
            "empirical": cover(test, pa), "mean_width": float((pa["hi"] - pa["lo"]).mean())}

    mu_c = eng._point(sanitize(cal))
    fixed = NormalizedConformal().fit(cal["price"], mu_c, np.ones(len(cal)))
    mu_t = eng._point(sanitize(test))
    flo, fhi = fixed.interval(mu_t, np.ones(len(test)), 0.10)
    q = np.quantile(test["days_since_trade"], [0, .25, .5, .75, 1.0])
    bucket = np.clip(np.searchsorted(q, test["days_since_trade"], side="right") - 1, 0, 3)
    inside_a = ((y >= p["lo"]) & (y <= p["hi"])).to_numpy()
    inside_f = (y >= flo) & (y <= fhi)
    res["conditional_coverage_by_staleness_quartile"] = {
        "adaptive": [float(inside_a[bucket == k].mean()) for k in range(4)],
        "fixed_width": [float(inside_f[bucket == k].mean()) for k in range(4)],
    }
    res["mean_width_90"] = {"adaptive": float((p["hi"] - p["lo"]).mean()),
                            "fixed_width": float((fhi - flo).mean())}

    ps = eng.predict(shifted, 0.10)
    res["shift"] = {"coverage_90_no_recal": cover(shifted, ps)}
    rec_df, hold = shifted.iloc[:600], shifted.iloc[600:]
    eng2 = copy.deepcopy(eng)
    xr = sanitize(rec_df)
    eng2.conf.fit(rec_df["price"].to_numpy(), eng2._point(xr), eng2._sigma(xr))
    res["shift"]["coverage_90_recalibrated_on_600"] = cover(hold, eng2.predict(hold, 0.10))
    res["shift"]["coverage_90_no_recal_same_holdout"] = cover(hold, eng.predict(hold, 0.10))

    if include_perf:
        big = generate_market(100_000, seed=SEED + 2)
        t1 = time.perf_counter()
        eng.predict(big, 0.10)
        dt = time.perf_counter() - t1
        lat = []
        for i in range(50):
            s = time.perf_counter()
            eng.predict(test.iloc[i:i + 1], 0.10)
            lat.append((time.perf_counter() - s) * 1000)
        res["perf"] = {"batch_100k_seconds": dt, "bonds_per_second": 100_000 / dt,
                       "single_bond_p50_ms": float(np.percentile(lat, 50)),
                       "single_bond_p95_ms": float(np.percentile(lat, 95))}
    res["total_runtime_seconds"] = time.time() - start
    return res


def main(out_dir: str = "results") -> dict:
    t0 = time.time()
    market = generate_market(12000, seed=SEED)
    train, cal, test = split(market)
    base = ComparableBaseline().fit(train)
    eng = ValuationEngine(seed=SEED).fit(train, cal)
    res = evaluate_engine(train, cal, test, eng, base, include_perf=True, t0=t0)

    Path(out_dir).mkdir(exist_ok=True)
    Path(out_dir, "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()