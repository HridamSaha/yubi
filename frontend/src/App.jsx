import React, { useEffect, useState } from "react";
import {
  BandLineChart,
  CalibrationCurveChart,
  QuartileCoverageChart,
} from "./components/Charts.jsx";

const DEFAULT_BOND = {
  coupon: 6.25,
  maturity: 7.5,
  benchmark: 4.35,
  rating: 4,
  sector: 1,
  log_issue_size: 5.5,
  days_since_trade: 22,
  n_trades_90d: 3,
};

const RATING_LABELS = {
  1: "1 (AAA)",
  2: "2 (AA)",
  3: "3 (A)",
  4: "4 (BBB+)",
  5: "5 (BBB)",
  6: "6 (BB+)",
  7: "7 (BB)",
  8: "8 (B)",
  9: "9 (B-)",
  10: "10 (CCC)",
};

const SECTORS = [
  "0 — Financials",
  "1 — Industrials",
  "2 — Utilities",
  "3 — Energy",
  "4 — Tech / Telecom",
  "5 — Consumer",
];

async function apiJson(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(body.detail || `Request failed (${res.status})`);
  }
  return body;
}

export default function App() {
  const [tab, setTab] = useState("desk");
  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [samples, setSamples] = useState([]);
  const [bond, setBond] = useState(DEFAULT_BOND);
  const [alpha, setAlpha] = useState(0.1);
  const [prediction, setPrediction] = useState(null);
  const [sweeps, setSweeps] = useState(null);
  const [loadingPred, setLoadingPred] = useState(false);
  const [error, setError] = useState("");

  // Regime shift state
  const [shiftParams, setShiftParams] = useState({
    rate_shift: 1.0,
    stale_scale: 1.8,
    recal_size: 600,
    n_samples: 2500,
  });
  const [shiftResult, setShiftResult] = useState(null);
  const [loadingShift, setLoadingShift] = useState(false);

  // Batch state
  const [batchResults, setBatchResults] = useState([]);
  const [loadingBatch, setLoadingBatch] = useState(false);

  useEffect(() => {
    Promise.all([
      apiJson("/api/health"),
      apiJson("/api/metrics"),
      apiJson("/api/sample-bonds"),
    ])
      .then(([h, m, s]) => {
        setHealth(h);
        setMetrics(m);
        setSamples(s.bonds || []);
      })
      .catch((err) => setError(`Backend unavailable: ${err.message}`));
  }, []);

  const runValuation = async (targetBond = bond, targetAlpha = alpha) => {
    setLoadingPred(true);
    setError("");
    try {
      const payload = {
        coupon: Number(targetBond.coupon),
        maturity: Number(targetBond.maturity),
        benchmark: Number(targetBond.benchmark),
        rating: targetBond.rating === "" || targetBond.rating === null ? null : Number(targetBond.rating),
        sector: targetBond.sector === "" || targetBond.sector === null ? null : Number(targetBond.sector),
        log_issue_size:
          targetBond.log_issue_size === "" || targetBond.log_issue_size === null
            ? null
            : Number(targetBond.log_issue_size),
        days_since_trade:
          targetBond.days_since_trade === "" || targetBond.days_since_trade === null
            ? null
            : Number(targetBond.days_since_trade),
        n_trades_90d:
          targetBond.n_trades_90d === "" || targetBond.n_trades_90d === null
            ? null
            : Number(targetBond.n_trades_90d),
      };
      const [predRes, sweepRes] = await Promise.all([
        apiJson("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ bonds: [payload], alpha: Number(targetAlpha) }),
        }),
        apiJson(`/api/curve-sweep?alpha=${Number(targetAlpha)}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }),
      ]);
      setPrediction(predRes.predictions[0]);
      setSweeps(sweepRes);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingPred(false);
    }
  };

  useEffect(() => {
    runValuation(DEFAULT_BOND, 0.1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const runShiftSim = async (e) => {
    if (e) e.preventDefault();
    setLoadingShift(true);
    setError("");
    try {
      const res = await apiJson("/api/simulate-shift", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(shiftParams),
      });
      setShiftResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingShift(false);
    }
  };

  const runBatchSamples = async () => {
    if (!samples.length) return;
    setLoadingBatch(true);
    setError("");
    try {
      const cleanBonds = samples.map(({ label, observed_price, ...rest }) => rest);
      const res = await apiJson("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ bonds: cleanBonds, alpha: Number(alpha) }),
      });
      setBatchResults(
        samples.map((s, idx) => ({
          ...s,
          pred: res.predictions[idx],
        }))
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingBatch(false);
    }
  };

  const applyPreset = (sample) => {
    const next = {
      coupon: sample.coupon,
      maturity: sample.maturity,
      benchmark: sample.benchmark,
      rating: sample.rating ?? "",
      sector: sample.sector ?? "",
      log_issue_size: sample.log_issue_size ?? "",
      days_since_trade: sample.days_since_trade ?? "",
      n_trades_90d: sample.n_trades_90d ?? "",
    };
    setBond(next);
    runValuation(next, alpha);
  };

  const fanBounds = prediction
    ? [
        Math.min(...Object.values(prediction.fan).map((f) => f.lo)),
        Math.max(...Object.values(prediction.fan).map((f) => f.hi)),
      ]
    : [0, 100];

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <h1 className="brand-title">
            Illiquid Bond Valuation &amp; Conformal Uncertainty Engine
            <span className="badge">Problem 2</span>
          </h1>
          <p className="subtitle">
            Spread-space Gradient Boosting + OOF Heteroskedastic Scale + Normalized Split-Conformal Intervals
          </p>
        </div>
        <div className="status-row">
          {health ? (
            <>
              <span className="badge badge-ok mono">API Online</span>
              <span className="badge mono">
                Train {health.n_train} / Cal {health.n_cal}
              </span>
              <span className="badge mono">q₉₀ = {health.conformal_q_90.toFixed(3)}</span>
            </>
          ) : (
            <span className="badge badge-warn">Connecting to backend…</span>
          )}
        </div>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <nav className="tabs">
        <button
          className={`tab-btn ${tab === "desk" ? "active" : ""}`}
          onClick={() => setTab("desk")}
        >
          1. Valuation Desk
        </button>
        <button
          className={`tab-btn ${tab === "benchmarks" ? "active" : ""}`}
          onClick={() => setTab("benchmarks")}
        >
          2. Calibration &amp; Benchmarks
        </button>
        <button
          className={`tab-btn ${tab === "shift" ? "active" : ""}`}
          onClick={() => {
            setTab("shift");
            if (!shiftResult) runShiftSim();
            if (!batchResults.length && samples.length) runBatchSamples();
          }}
        >
          3. Regime Shift &amp; Portfolio
        </button>
      </nav>

      {tab === "desk" && (
        <div className="grid-2">
          <section className="card">
            <h2 className="card-title">Bond Inputs &amp; Confidence</h2>
            <p className="card-note">
              Load a market preset or edit terms below. Optional liquidity/credit fields can be cleared to test native NaN handling.
            </p>
            <div className="presets">
              {samples.map((s) => (
                <button key={s.label} className="chip" onClick={() => applyPreset(s)}>
                  {s.label}
                </button>
              ))}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                runValuation();
              }}
            >
              <div className="form-grid">
                <div className="field">
                  <label>Coupon (%)*</label>
                  <input
                    type="number"
                    step="0.05"
                    required
                    value={bond.coupon}
                    onChange={(e) => setBond({ ...bond, coupon: e.target.value })}
                  />
                </div>
                <div className="field">
                  <label>Maturity (yrs)*</label>
                  <input
                    type="number"
                    step="0.25"
                    required
                    value={bond.maturity}
                    onChange={(e) => setBond({ ...bond, maturity: e.target.value })}
                  />
                </div>
                <div className="field">
                  <label>Benchmark Yield (%)*</label>
                  <input
                    type="number"
                    step="0.05"
                    required
                    value={bond.benchmark}
                    onChange={(e) => setBond({ ...bond, benchmark: e.target.value })}
                  />
                </div>
                <div className="field">
                  <label>Confidence (1 − α)</label>
                  <select
                    value={alpha}
                    onChange={(e) => {
                      const nextAlpha = parseFloat(e.target.value);
                      setAlpha(nextAlpha);
                      runValuation(bond, nextAlpha);
                    }}
                  >
                    <option value={0.5}>50% (α = 0.50)</option>
                    <option value={0.2}>80% (α = 0.20)</option>
                    <option value={0.1}>90% (α = 0.10)</option>
                    <option value={0.05}>95% (α = 0.05)</option>
                  </select>
                </div>
                <div className="field">
                  <label>Rating (1=AAA..10=CCC)</label>
                  <select
                    value={bond.rating}
                    onChange={(e) => setBond({ ...bond, rating: e.target.value })}
                  >
                    <option value="">Missing (NaN)</option>
                    {Object.entries(RATING_LABELS).map(([k, lbl]) => (
                      <option key={k} value={k}>
                        {lbl}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label>Sector</label>
                  <select
                    value={bond.sector}
                    onChange={(e) => setBond({ ...bond, sector: e.target.value })}
                  >
                    <option value="">Missing (NaN)</option>
                    {SECTORS.map((lbl, idx) => (
                      <option key={idx} value={idx}>
                        {lbl}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label>Days Since Last Trade</label>
                  <input
                    type="number"
                    step="1"
                    placeholder="NaN"
                    value={bond.days_since_trade}
                    onChange={(e) => setBond({ ...bond, days_since_trade: e.target.value })}
                  />
                </div>
                <div className="field">
                  <label>90d Trade Count</label>
                  <input
                    type="number"
                    step="1"
                    placeholder="NaN"
                    value={bond.n_trades_90d}
                    onChange={(e) => setBond({ ...bond, n_trades_90d: e.target.value })}
                  />
                </div>
                <div className="field full">
                  <label>Log Issue Size</label>
                  <input
                    type="number"
                    step="0.1"
                    placeholder="NaN"
                    value={bond.log_issue_size}
                    onChange={(e) => setBond({ ...bond, log_issue_size: e.target.value })}
                  />
                </div>
              </div>
              <button className="btn-primary" type="submit" disabled={loadingPred}>
                {loadingPred ? "Pricing…" : "Price Bond & Calibrate Interval"}
              </button>
            </form>
          </section>

          <div>
            {prediction && (
              <>
                <div className="hero-metrics">
                  <div className="metric-box">
                    <div className="metric-label">Fair Price Estimate</div>
                    <div className="metric-value mono" style={{ color: "var(--accent)" }}>
                      {prediction.point.toFixed(2)}
                    </div>
                    <div className="metric-sub">per 100 face value</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label">
                      {Math.round((1 - alpha) * 100)}% Conformal Band
                    </div>
                    <div className="metric-value mono" style={{ color: "var(--emerald)" }}>
                      [{prediction.lo.toFixed(2)}, {prediction.hi.toFixed(2)}]
                    </div>
                    <div className="metric-sub mono">width {prediction.width.toFixed(2)} pts</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label">Predicted Spread</div>
                    <div className="metric-value mono">
                      +{prediction.spread_bps.toFixed(0)} bp
                    </div>
                    <div className="metric-sub mono">
                      yield {prediction.yield_hat.toFixed(2)}%
                    </div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label">Learned Scale σ(x)</div>
                    <div className="metric-value mono" style={{ color: "var(--amber)" }}>
                      {prediction.sigma.toFixed(3)}
                    </div>
                    <div className="metric-sub mono">q = {prediction.conformal_q.toFixed(3)}</div>
                  </div>
                </div>

                <div className="card">
                  <h3 className="card-title">Nested Conformal Prediction Fan</h3>
                  <div className="fan-list">
                    {Object.entries(prediction.fan).map(([label, item]) => {
                      const span = Math.max(fanBounds[1] - fanBounds[0], 1e-3);
                      const leftPct = ((item.lo - fanBounds[0]) / span) * 100;
                      const widthPct = ((item.hi - item.lo) / span) * 100;
                      const pointPct = ((prediction.point - fanBounds[0]) / span) * 100;
                      return (
                        <div className="fan-row" key={label}>
                          <span className="mono" style={{ color: "var(--muted)" }}>
                            {label}
                          </span>
                          <div className="fan-track">
                            <div
                              className="fan-bar"
                              style={{ left: `${leftPct}%`, width: `${Math.max(widthPct, 1)}%` }}
                            />
                            <div className="fan-point" style={{ left: `${pointPct}%` }} />
                          </div>
                          <span className="mono" style={{ textAlign: "right" }}>
                            [{item.lo.toFixed(2)}, {item.hi.toFixed(2)}]
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </>
            )}

            {sweeps && (
              <div className="grid-charts">
                <div className="card">
                  <h3 className="card-title">Rate Sensitivity (-100bp to +200bp)</h3>
                  <p className="card-note">
                    Spread-space GBM extrapolates across rate shifts via the deterministic bond formula; price remains monotonic in yield.
                  </p>
                  <BandLineChart
                    data={sweeps.rate_sweep}
                    xKey="shift_bps"
                    xFormat={(v) => `${v >= 0 ? "+" : ""}${v}bp`}
                    yLabel="Price"
                    color="#38bdf8"
                    showBand={true}
                  />
                </div>
                <div className="card">
                  <h3 className="card-title">Staleness Adaptivity (0 to 120d)</h3>
                  <p className="card-note">
                    Interval width grows automatically for stale quotes via the out-of-fold residual scale σ(x).
                  </p>
                  <BandLineChart
                    data={sweeps.staleness_sweep}
                    xKey="days_since_trade"
                    xFormat={(v) => `${v}d`}
                    yLabel="Width"
                    color="#fbbf24"
                    showBand={false}
                  />
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {tab === "benchmarks" && metrics && (
        <div>
          <div className="kpi-grid">
            <div className="card">
              <div className="metric-label">Engine MAE vs Baseline</div>
              <div className="metric-value mono" style={{ color: "var(--emerald)" }}>
                {metrics.gbm.mae.toFixed(3)}
              </div>
              <div className="metric-sub mono">
                Comparable baseline: {metrics.baseline.mae.toFixed(3)}
              </div>
            </div>
            <div className="card">
              <div className="metric-label">90% Empirical Coverage</div>
              <div className="metric-value mono" style={{ color: "var(--accent)" }}>
                {(metrics.calibration["0.90"].empirical * 100).toFixed(1)}%
              </div>
              <div className="metric-sub mono">
                Mean width: {metrics.mean_width_90.adaptive.toFixed(2)} pts
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Shifted Regime (90% Target)</div>
              <div className="metric-value mono" style={{ color: "var(--emerald)" }}>
                {(metrics.shift.coverage_90_no_recal * 100).toFixed(1)}%
              </div>
              <div className="metric-sub">+100bp rates &amp; 1.8× staleness</div>
            </div>
            <div className="card">
              <div className="metric-label">Batch Throughput</div>
              <div className="metric-value mono">
                {metrics.perf.bonds_per_second > 0
                  ? `${Math.round(metrics.perf.bonds_per_second).toLocaleString()}/s`
                  : "Vectorised"}
              </div>
              <div className="metric-sub mono">
                {metrics.perf.single_bond_p95_ms > 0
                  ? `Single p95: ${metrics.perf.single_bond_p95_ms.toFixed(1)} ms`
                  : "100k batch ready"}
              </div>
            </div>
          </div>

          <div className="grid-charts">
            <div className="card">
              <h3 className="card-title">Calibration Curve (Nominal vs Empirical)</h3>
              <p className="card-note">
                Split-conformal guarantees finite-sample marginal coverage across confidence levels (50%–95%).
              </p>
              <CalibrationCurveChart calibration={metrics.calibration} />
              <div className="legend">
                <span>
                  <span className="legend-dot" style={{ background: "#34d399" }} />
                  Empirical Coverage
                </span>
                <span>
                  <span className="legend-dot" style={{ background: "#8ea0bd" }} />
                  Ideal Diagonal
                </span>
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">90% Coverage by Staleness Quartile</h3>
              <p className="card-note">
                Fixed-width conformal under-covers stale bonds (Q4); normalized conformal holds coverage across all liquidity quartiles.
              </p>
              <QuartileCoverageChart quartiles={metrics.conditional_coverage_by_staleness_quartile} />
              <div className="legend">
                <span>
                  <span className="legend-dot" style={{ background: "#38bdf8" }} />
                  Adaptive Normalized
                </span>
                <span>
                  <span className="legend-dot" style={{ background: "#fb7185" }} />
                  Fixed-Width
                </span>
                <span>
                  <span className="legend-dot" style={{ background: "#fbbf24" }} />
                  90% Target
                </span>
              </div>
            </div>
          </div>
        </div>
      )}

      {tab === "shift" && (
        <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
          <section className="card">
            <h2 className="card-title">Regime Shift Stress Lab &amp; Rolling Conformal Recalibration</h2>
            <p className="card-note">
              Simulate out-of-sample rate and staleness shocks and test millisecond conformal recalibration on a small slice of recent trades without retraining the GBMs.
            </p>
            <form onSubmit={runShiftSim} className="form-grid" style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))" }}>
              <div className="field">
                <label>Rate Shift (% pts)</label>
                <input
                  type="number"
                  step="0.25"
                  min="-3"
                  max="5"
                  value={shiftParams.rate_shift}
                  onChange={(e) => setShiftParams({ ...shiftParams, rate_shift: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>Staleness Scale (×)</label>
                <input
                  type="number"
                  step="0.2"
                  min="0.2"
                  max="5"
                  value={shiftParams.stale_scale}
                  onChange={(e) => setShiftParams({ ...shiftParams, stale_scale: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>Recalibration Sample</label>
                <input
                  type="number"
                  step="50"
                  min="50"
                  max="1500"
                  value={shiftParams.recal_size}
                  onChange={(e) => setShiftParams({ ...shiftParams, recal_size: Number(e.target.value) })}
                />
              </div>
              <div className="field" style={{ justifyContent: "flex-end" }}>
                <button className="btn-primary" style={{ marginTop: 0 }} disabled={loadingShift}>
                  {loadingShift ? "Simulating…" : "Run Shift Simulation"}
                </button>
              </div>
            </form>

            {shiftResult && (
              <div className="hero-metrics" style={{ marginTop: "16px", marginBottom: 0 }}>
                <div className="metric-box">
                  <div className="metric-label">Holdout MAE</div>
                  <div className="metric-value mono">{shiftResult.mae_holdout.toFixed(3)}</div>
                  <div className="metric-sub mono">
                    {shiftResult.n_holdout} out-of-sample bonds
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">90% Coverage (No Recal)</div>
                  <div className="metric-value mono" style={{ color: "var(--accent)" }}>
                    {(shiftResult.coverage_90_no_recal * 100).toFixed(1)}%
                  </div>
                  <div className="metric-sub mono">
                    q = {shiftResult.q_before.toFixed(3)}, width {shiftResult.mean_width_no_recal.toFixed(2)}
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">90% Coverage (Recalibrated)</div>
                  <div className="metric-value mono" style={{ color: "var(--emerald)" }}>
                    {(shiftResult.coverage_90_recalibrated * 100).toFixed(1)}%
                  </div>
                  <div className="metric-sub mono">
                    q = {shiftResult.q_after.toFixed(3)}, width {shiftResult.mean_width_recalibrated.toFixed(2)}
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Shock Applied</div>
                  <div className="metric-value mono" style={{ color: "var(--amber)" }}>
                    {shiftResult.rate_shift_bps >= 0 ? "+" : ""}
                    {shiftResult.rate_shift_bps}bp / {shiftResult.stale_scale}×
                  </div>
                  <div className="metric-sub mono">recal n = {shiftResult.n_recal}</div>
                </div>
              </div>
            )}
          </section>

          <section className="card">
            <h2 className="card-title">
              Sample Portfolio Batch Valuation ({Math.round((1 - alpha) * 100)}% Confidence)
              <button className="btn-secondary" onClick={runBatchSamples} disabled={loadingBatch}>
                {loadingBatch ? "Refreshing…" : "Re-price Batch"}
              </button>
            </h2>
            <div style={{ overflowX: "auto" }}>
              <table>
                <thead>
                  <tr>
                    <th>Bond Profile</th>
                    <th>Coupon</th>
                    <th>Mat</th>
                    <th>Rating</th>
                    <th>Stale (d)</th>
                    <th>Point Price</th>
                    <th>Interval [lo, hi]</th>
                    <th>Width</th>
                    <th>σ(x)</th>
                    <th>Observed</th>
                  </tr>
                </thead>
                <tbody className="mono">
                  {batchResults.map((row) => (
                    <tr key={row.label}>
                      <td style={{ fontFamily: "var(--font-sans)", fontWeight: 600 }}>{row.label}</td>
                      <td>{row.coupon.toFixed(2)}%</td>
                      <td>{row.maturity.toFixed(1)}y</td>
                      <td>{row.rating ?? "NaN"}</td>
                      <td>{row.days_since_trade ?? "NaN"}</td>
                      <td style={{ color: "var(--accent)", fontWeight: 700 }}>{row.pred.point.toFixed(2)}</td>
                      <td style={{ color: "var(--emerald)" }}>
                        [{row.pred.lo.toFixed(2)}, {row.pred.hi.toFixed(2)}]
                      </td>
                      <td>{row.pred.width.toFixed(2)}</td>
                      <td>{row.pred.sigma.toFixed(3)}</td>
                      <td>{row.observed_price !== null ? row.observed_price.toFixed(2) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
