# Yubi Challenge – Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Prices thinly traded fixed-income instruments and outputs a **point fair-value estimate plus calibrated prediction intervals** using spread-space gradient boosting and normalized split-conformal prediction, complete with a **FastAPI backend** and **React Valuation Desk UI**.

## One-Command Execution

```bash
make run          # or: docker build -t yubi-p2 . && docker run --rm yubi-p2
make test         # invariant, edge-case, and API tests
```

`make run` generates a synthetic illiquid bond market, fits the valuation engine, evaluates in-sample calibration, staleness-quartile adaptivity, rate+staleness shift resilience, and throughput, and writes `results/metrics.json`.

## Running Backend & Frontend

```bash
# Terminal 1 — FastAPI backend (http://127.0.0.1:8000)
make api          # or: PYTHONPATH=src python -m uvicorn illiquid.api:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite frontend (http://127.0.0.1:5173)
cd frontend && npm install && npm run dev
```

## Execution Flow

```
generate_market ─► split train / calibration / test
   train ─► implied yield (vectorised bisection) ─► spread = yield − benchmark curve
         ─► GBM #1: spread(features)                     (point spread model)
         ─► 5-fold OOF price residuals ─► GBM #2: |res|(features)  (scale σ(x))
   calibration ─► normalized scores |y − μ(x)| / σ(x) ─► finite-sample quantile q
   predict(x, α) ─► point = bond_price(coupon, T, benchmark + spread̂)
                 ─► interval = μ ± q·σ(x), clipped to ≥ 0
```

## Repository Layout

```
src/illiquid/
  data.py        synthetic bond market, pricing formula, implied yield bisection
  engine.py      ValuationEngine (spread GBM + OOF scale GBM + conformal)
  conformal.py   normalized split-conformal calibration
  baseline.py    comparable-bond (rating × maturity) median baseline
  run.py         end-to-end benchmark & metrics.json generator
  api.py         FastAPI service (/api/predict, /api/curve-sweep, /api/simulate-shift, /api/metrics)
frontend/        React + Vite interactive Valuation Desk, Calibration, and Shift Lab UI
tests/           invariant, adversarial, and FastAPI endpoint test suites
```
