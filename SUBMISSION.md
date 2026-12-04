# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** https://github.com/HridamSaha/yubi
**Target Commit Hash:** [Exact 7-to-40 character SHA]

## 1. Problem Definition
Illiquid fixed-income bonds trade infrequently, leaving desks without reliable marks. An inference engine must output fair-value point estimates alongside mathematically grounded prediction intervals that widen automatically for higher credit risk, longer duration, or stale quotes.

## 2. Solution Approach with Use Case
A desk submits bond terms (`coupon`, `maturity`, `rating`, `sector`, `log_issue_size`, `days_since_trade`, `n_trades_90d`, live `benchmark`) and confidence level `1 − α`.

1. Required inputs (`coupon`, `maturity`, `benchmark`) are verified finite; bounds are clipped and missing optional features remain `NaN`.
2. A gradient-boosted model predicts credit/illiquidity spread over the benchmark curve, converting yield to price via the deterministic bond formula.
3. A second GBM learns residual scale `σ(x)` from out-of-fold residuals; a held-out conformal quantile yields calibrated `[lo, hi]` intervals.
4. FastAPI exposes pricing, sensitivity curves, and regime-shift stress testing to a React Valuation Desk UI.

**Trade-offs:** Modelling spread rather than raw price enables extrapolation across rate regimes; split conformal trades a calibration split for distribution-free finite-sample coverage; `HistGradientBoostingRegressor` handles `NaN`s natively.

## 3. User Interface Design
A React + Vite Valuation Desk (`frontend/`) communicates with FastAPI (`src/illiquid/api.py`) across three views:
- **Valuation Desk:** Live bond pricer, market presets, nested 50%–95% prediction fan, benchmark rate-shift curve (`-100bp` to `+200bp`), and staleness-width adaptivity curve (`0–120d`).
- **Calibration & Benchmarks:** Nominal vs. empirical calibration curve and staleness-quartile coverage comparing adaptive vs. fixed-width conformal.
- **Regime Shift & Portfolio:** Rate/staleness shock simulator with rolling conformal recalibration and batch portfolio pricing table.

## 4. System Architecture & Technical Approach
- **Pricing & Yield Inversion:** Annual-pay discounting `price = Σ coupon·(1+y)^−t + 100·(1+y)^−T` with `y = benchmark(T) + s(x)`. Vectorised 60-step bisection (`implied_yield`) recovers training yields; `s(x) = implied_yield − benchmark`.
- **Uncertainty Calibration:** `sigma` GBM fits `|y − μ_OOF(x)|` via 5-fold cross-validation to prevent in-sample shrinkage. On the calibration set, normalized scores `|y − μ(x)| / σ(x)` yield finite-sample quantile `q = ⌈(n+1)(1−α)⌉/n`. Intervals `μ(x) ± q·σ(x)` are floored at `0`.

## 5. Invariants, Concurrency & Edge Conditions
Enforced by `tests/test_invariants.py` and `tests/test_api.py`:
- `0 ≤ lo ≤ point ≤ hi`, finite outputs, nested intervals (`50% ⊂ 80% ⊂ 90% ⊂ 95%`).
- Empirical coverage within ±3 pts of nominal (50%/80%/90%); ≥85% coverage under `+100bp` rate and `1.8×` staleness shift.
- Price non-increasing in benchmark yield; wider intervals for stalest vs. freshest quartile.
- Seed determinism, row-order/batching invariance, par-bond parity (`100.0`), bisection round-trip (`1e-6`), and finite-sample `q` boundaries.
- Edge cases: `NaN` optional features handled; invalid `α` or missing/NaN required fields rejected (`ValueError` / HTTP 422); extreme inputs clipped; empty inputs safe. Post-`fit`, `ValuationEngine` is stateless for concurrent requests.

## 6. Empirical Benchmarks & Performance Metrics
Synthetic market (`12,000` bonds: `6,000` train / `2,400` calibration / `3,600` test, seed 7) simulated from a Nelson-Siegel curve, credit spread, illiquidity premium, and heteroskedastic noise:
- **Point Error (MAE / RMSE):** Baseline `3.774 / 5.120` vs. Engine `0.928 / 1.240`.
- **Calibration (50% / 70% / 80% / 90% / 95%):** Empirical `53.0% / 73.4% / 82.4% / 91.9% / 95.9%`.
- **90% Staleness-Quartile Coverage (Q1→Q4):** Adaptive `91.4, 91.1, 92.0, 93.1%` (mean width `4.34`) vs. Fixed-width `96.7, 94.9, 92.4, 78.9%` (mean width `4.17`).
- **Shift (+100bp, 1.8× staleness):** `91.85%` coverage without recalibration; `90.91%` after 600-trade recalibration.
- **Throughput:** `~77,600` bonds/s batch (`100k` in `1.29 s`); single-bond p95 `~64.7 ms`.

## 7. Trade-Off Analysis & Scalability Limits
- Split conformal guarantees **marginal**, not conditional per-bond coverage; quartile checks approximate conditional behaviour.
- Synthetic shifts preserve the spread mechanism; real credit-spread shocks break exchangeability and require rolling conformal recalibration (`conf.fit` takes milliseconds) or weighted conformal.
- **10× Bottleneck:** Single-bond latency is dominated by pandas DataFrame creation and sklearn wrapper overhead rather than tree inference. Remediation: bypass pandas with contiguous NumPy arrays, export trees to ONNX/LightGBM, and pre-cache `q` per confidence tier.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Claude (Anthropic) and Gemini (Google) for scaffolding, FastAPI/React implementation, and test expansion.
- **AI Bug Fixed:** Initial AI scaffolding regressed *price* directly via GBM, dropping shifted (`+100bp`) 90% coverage to **23.1%** because trees cannot extrapolate beyond training price levels. Diagnosis: rate shifts break price-space exchangeability. Fix: predict spread over the benchmark curve and apply the analytical bond formula, restoring shifted coverage to **91.85%**.
