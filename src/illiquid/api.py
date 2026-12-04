"""FastAPI backend for Illiquid Asset Valuation & Uncertainty Calibration."""
from __future__ import annotations

import copy
import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .baseline import ComparableBaseline
from .data import FEATURES, generate_market
from .engine import ValuationEngine, sanitize
from .run import SEED, cover, evaluate_engine, split

FAN_ALPHAS = [("50%", 0.50), ("80%", 0.20), ("90%", 0.10), ("95%", 0.05)]
METRICS_PATH = Path(__file__).resolve().parents[2] / "results" / "metrics.json"
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


class BondInput(BaseModel):
    coupon: float = Field(..., description="Annual coupon rate in %")
    maturity: float = Field(..., description="Time to maturity in years")
    benchmark: float = Field(..., description="Live risk-free benchmark yield in %")
    rating: Optional[float] = Field(5.0, description="Credit rating 1 (AAA) to 10 (CCC)")
    sector: Optional[float] = Field(1.0, description="Sector code 0..5")
    log_issue_size: Optional[float] = Field(5.5, description="Log issue size")
    days_since_trade: Optional[float] = Field(20.0, description="Days since last trade")
    n_trades_90d: Optional[float] = Field(3.0, description="Observed trades in last 90 days")

    @field_validator("coupon", "maturity", "benchmark")
    @classmethod
    def check_required_finite(cls, v: float) -> float:
        if v is None or not math.isfinite(v):
            raise ValueError("coupon, maturity, and benchmark must be finite numbers")
        return float(v)


class PredictRequest(BaseModel):
    bonds: list[BondInput] = Field(..., max_length=5000)
    alpha: float = Field(0.10, gt=0.0, lt=1.0, description="Miscoverage rate in (0, 1)")


class ShiftSimRequest(BaseModel):
    rate_shift: float = Field(1.0, ge=-3.0, le=5.0, description="Benchmark rate shift in % pts")
    stale_scale: float = Field(1.8, ge=0.2, le=5.0, description="Staleness multiplier")
    recal_size: int = Field(600, ge=50, le=1500, description="Recent trades used for recalibration")
    n_samples: int = Field(2500, ge=300, le=5000, description="Shifted regime sample size")


class EngineState:
    """Holds fitted valuation engine, calibration splits, and benchmark metrics."""

    def __init__(self) -> None:
        market = generate_market(12000, seed=SEED)
        self.train, self.cal, self.test = split(market)
        self.engine = ValuationEngine(seed=SEED).fit(self.train, self.cal)
        self.baseline = ComparableBaseline().fit(self.train)
        self.metrics = self._load_or_compute_metrics()

    def _load_or_compute_metrics(self) -> dict[str, Any]:
        if METRICS_PATH.exists():
            try:
                return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        return evaluate_engine(self.train, self.cal, self.test, self.engine, self.baseline,
                               include_perf=True)


_STATE: Optional[EngineState] = None


def get_state() -> EngineState:
    global _STATE
    if _STATE is None:
        _STATE = EngineState()
    return _STATE


def _bonds_to_df(bonds: list[BondInput]) -> pd.DataFrame:
    cols = FEATURES + ["benchmark"]
    if not bonds:
        return pd.DataFrame(columns=cols, dtype=float)
    rows = []
    for b in bonds:
        d = b.model_dump()
        rows.append({c: (np.nan if d[c] is None else float(d[c])) for c in cols})
    return pd.DataFrame(rows, columns=cols)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_state()
    yield


app = FastAPI(
    title="Yubi Illiquid Bond Valuation & Uncertainty Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    st = get_state()
    return {
        "status": "ok",
        "seed": SEED,
        "n_train": len(st.train),
        "n_cal": len(st.cal),
        "n_test": len(st.test),
        "conformal_q_90": round(st.engine.conf.quantile(0.10), 6),
        "conformal_q_95": round(st.engine.conf.quantile(0.05), 6),
    }


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    return get_state().metrics


@app.get("/api/sample-bonds")
def sample_bonds() -> dict[str, Any]:
    st = get_state()
    test = st.test
    picks = []
    # Select representative bonds across ratings & staleness levels
    subsets = [
        ("Fresh AAA Corporate", test[(test["rating"] <= 2) & (test["days_since_trade"] <= 10)].head(1)),
        ("Liquid Mid-Grade BBB", test[(test["rating"].between(4, 5)) & (test["days_since_trade"] <= 15)].head(1)),
        ("Stale High-Yield B/CCC", test[(test["rating"] >= 8) & (test["days_since_trade"] >= 45)].head(1)),
        ("Long-Duration 15Y+", test[test["maturity"] >= 15].head(1)),
        ("Thinly Traded Small Issue", test[test["log_issue_size"] <= 4.3].head(1)),
    ]
    for label, sub in subsets:
        if len(sub) > 0:
            row = sub.iloc[0]
            picks.append(
                {
                    "label": label,
                    "coupon": round(float(row["coupon"]), 3),
                    "maturity": round(float(row["maturity"]), 2),
                    "benchmark": round(float(row["benchmark"]), 3),
                    "rating": int(row["rating"]),
                    "sector": int(row["sector"]),
                    "log_issue_size": round(float(row["log_issue_size"]), 2),
                    "days_since_trade": round(float(row["days_since_trade"]), 1),
                    "n_trades_90d": int(row["n_trades_90d"]),
                    "observed_price": round(float(row["price"]), 3),
                }
            )
    # Add a partial-feature edge case bond
    picks.append(
        {
            "label": "Missing Optional Fields (NaN)",
            "coupon": 6.25,
            "maturity": 7.5,
            "benchmark": 4.35,
            "rating": None,
            "sector": None,
            "log_issue_size": None,
            "days_since_trade": None,
            "n_trades_90d": None,
            "observed_price": None,
        }
    )
    return {"bonds": picks}


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    st = get_state()
    df = _bonds_to_df(req.bonds)
    if len(df) == 0:
        return {"count": 0, "alpha": req.alpha, "confidence": 1.0 - req.alpha, "predictions": []}

    try:
        detailed = st.engine.predict_detailed(df, alpha=req.alpha)
        fans = {label: st.engine.predict(df, alpha=a) for label, a in FAN_ALPHAS}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    out = []
    for i in range(len(detailed)):
        row = detailed.iloc[i]
        fan_items = {}
        for label, _ in FAN_ALPHAS:
            frow = fans[label].iloc[i]
            fan_items[label] = {
                "lo": round(float(frow["lo"]), 4),
                "hi": round(float(frow["hi"]), 4),
                "width": round(float(frow["hi"] - frow["lo"]), 4),
            }
        out.append(
            {
                "point": round(float(row["point"]), 4),
                "lo": round(float(row["lo"]), 4),
                "hi": round(float(row["hi"]), 4),
                "width": round(float(row["hi"] - row["lo"]), 4),
                "sigma": round(float(row["sigma"]), 4),
                "spread": round(float(row["spread"]), 4),
                "spread_bps": round(float(row["spread"]) * 100.0, 1),
                "yield_hat": round(float(row["yield_hat"]), 4),
                "conformal_q": round(float(row["conformal_q"]), 4),
                "fan": fan_items,
            }
        )
    return {
        "count": len(out),
        "alpha": req.alpha,
        "confidence": round(1.0 - req.alpha, 4),
        "predictions": out,
    }


@app.post("/api/curve-sweep")
def curve_sweep(bond: BondInput, alpha: float = 0.10) -> dict[str, Any]:
    if not (0.0 < alpha < 1.0):
        raise HTTPException(status_code=422, detail="alpha must be in (0, 1)")
    st = get_state()
    base_df = _bonds_to_df([bond])

    # 1. Benchmark yield shift sweep (-100bp to +200bp)
    shifts = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    rate_df = pd.concat([base_df] * len(shifts), ignore_index=True)
    rate_df["benchmark"] = rate_df["benchmark"] + np.array(shifts, dtype=float)
    rate_pred = st.engine.predict(rate_df, alpha=alpha)
    rate_sweep = [
        {
            "shift_bps": int(round(s * 100)),
            "benchmark": round(float(rate_df["benchmark"].iloc[i]), 3),
            "point": round(float(rate_pred["point"].iloc[i]), 3),
            "lo": round(float(rate_pred["lo"].iloc[i]), 3),
            "hi": round(float(rate_pred["hi"].iloc[i]), 3),
            "width": round(float(rate_pred["hi"].iloc[i] - rate_pred["lo"].iloc[i]), 3),
        }
        for i, s in enumerate(shifts)
    ]

    # 2. Staleness sweep (0 to 120 days since trade)
    days = [0, 5, 15, 30, 45, 60, 90, 120]
    stale_df = pd.concat([base_df] * len(days), ignore_index=True)
    stale_df["days_since_trade"] = np.array(days, dtype=float)
    stale_pred = st.engine.predict(stale_df, alpha=alpha)
    staleness_sweep = [
        {
            "days_since_trade": int(d),
            "point": round(float(stale_pred["point"].iloc[i]), 3),
            "lo": round(float(stale_pred["lo"].iloc[i]), 3),
            "hi": round(float(stale_pred["hi"].iloc[i]), 3),
            "width": round(float(stale_pred["hi"].iloc[i] - stale_pred["lo"].iloc[i]), 3),
            "sigma": round(float(stale_pred["sigma"].iloc[i]), 3),
        }
        for i, d in enumerate(days)
    ]

    return {"alpha": alpha, "rate_sweep": rate_sweep, "staleness_sweep": staleness_sweep}


@app.post("/api/simulate-shift")
def simulate_shift(req: ShiftSimRequest) -> dict[str, Any]:
    st = get_state()
    if req.recal_size >= req.n_samples - 100:
        raise HTTPException(
            status_code=422, detail="recal_size must be at least 100 smaller than n_samples"
        )
    shifted = generate_market(
        req.n_samples,
        seed=SEED + 101,
        rate_shift=req.rate_shift,
        stale_scale=req.stale_scale,
    )
    rec_df, hold = shifted.iloc[: req.recal_size], shifted.iloc[req.recal_size :]

    p_no_recal = st.engine.predict(hold, alpha=0.10)
    eng_recal = copy.deepcopy(st.engine)
    xr = sanitize(rec_df)
    eng_recal.conf.fit(rec_df["price"].to_numpy(), eng_recal._point(xr), eng_recal._sigma(xr))
    p_recal = eng_recal.predict(hold, alpha=0.10)

    y_hold = hold["price"].to_numpy()
    return {
        "rate_shift_bps": int(round(req.rate_shift * 100)),
        "stale_scale": req.stale_scale,
        "n_recal": len(rec_df),
        "n_holdout": len(hold),
        "mae_holdout": round(float(np.mean(np.abs(y_hold - p_no_recal["point"]))), 4),
        "coverage_90_no_recal": round(cover(hold, p_no_recal), 4),
        "mean_width_no_recal": round(float((p_no_recal["hi"] - p_no_recal["lo"]).mean()), 4),
        "coverage_90_recalibrated": round(cover(hold, p_recal), 4),
        "mean_width_recalibrated": round(float((p_recal["hi"] - p_recal["lo"]).mean()), 4),
        "q_before": round(st.engine.conf.quantile(0.10), 4),
        "q_after": round(eng_recal.conf.quantile(0.10), 4),
    }


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
