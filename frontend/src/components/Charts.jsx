import React from "react";

function buildBounds(values, pad = 0.08) {
  const minVal = Math.min(...values);
  const maxVal = Math.max(...values);
  const span = Math.max(maxVal - minVal, 1e-3);
  return [minVal - span * pad, maxVal + span * pad];
}

export function BandLineChart({
  data,
  xKey,
  xFormat = (v) => String(v),
  yLabel = "",
  color = "#38bdf8",
  showBand = true,
  height = 220,
}) {
  if (!data || data.length === 0) return null;
  const W = 520;
  const H = height;
  const pad = { top: 18, right: 20, bottom: 32, left: 52 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const yVals = showBand
    ? data.flatMap((d) => [d.lo, d.hi, d.point])
    : data.map((d) => d.width);
  const [yMin, yMax] = buildBounds(yVals);

  const sx = (i) => pad.left + (i / Math.max(data.length - 1, 1)) * pw;
  const sy = (v) => pad.top + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;

  const linePts = data
    .map((d, i) => `${sx(i).toFixed(1)},${sy(showBand ? d.point : d.width).toFixed(1)}`)
    .join(" ");

  const bandPolygon = showBand
    ? [
        ...data.map((d, i) => `${sx(i).toFixed(1)},${sy(d.hi).toFixed(1)}`),
        ...[...data].reverse().map((d, revI) => {
          const i = data.length - 1 - revI;
          return `${sx(i).toFixed(1)},${sy(d.lo).toFixed(1)}`;
        }),
      ].join(" ")
    : "";

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => yMin + t * (yMax - yMin));

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
      {ticks.map((tv, idx) => {
        const y = sy(tv);
        return (
          <g key={idx}>
            <line x1={pad.left} x2={W - pad.right} y1={y} y2={y} stroke="#23314d" strokeDasharray="3 3" />
            <text x={pad.left - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#8ea0bd">
              {tv.toFixed(1)}
            </text>
          </g>
        );
      })}
      {showBand && <polygon points={bandPolygon} fill={color} fillOpacity="0.16" />}
      <polyline fill="none" stroke={color} strokeWidth="2.5" points={linePts} />
      {data.map((d, i) => (
        <g key={i}>
          <circle
            cx={sx(i)}
            cy={sy(showBand ? d.point : d.width)}
            r="3.3"
            fill={color}
          />
          {(i === 0 || i === data.length - 1 || i % 2 === 0) && (
            <text x={sx(i)} y={H - 10} textAnchor="middle" fontSize="10" fill="#8ea0bd">
              {xFormat(d[xKey])}
            </text>
          )}
        </g>
      ))}
      {yLabel && (
        <text x={12} y={pad.top + 8} fontSize="10" fill="#8ea0bd">
          {yLabel}
        </text>
      )}
    </svg>
  );
}

export function CalibrationCurveChart({ calibration }) {
  if (!calibration) return null;
  const entries = Object.entries(calibration)
    .map(([nom, v]) => ({ nominal: parseFloat(nom), empirical: v.empirical, width: v.mean_width }))
    .sort((a, b) => a.nominal - b.nominal);

  const W = 520;
  const H = 235;
  const pad = { top: 20, right: 24, bottom: 34, left: 48 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const sx = (v) => pad.left + ((v - 0.45) / 0.55) * pw;
  const sy = (v) => pad.top + ph - ((v - 0.45) / 0.55) * ph;

  const pts = entries.map((e) => `${sx(e.nominal).toFixed(1)},${sy(e.empirical).toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
      {[0.5, 0.6, 0.7, 0.8, 0.9, 1.0].map((v) => (
        <g key={v}>
          <line x1={pad.left} x2={W - pad.right} y1={sy(v)} y2={sy(v)} stroke="#23314d" strokeDasharray="3 3" />
          <text x={pad.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fill="#8ea0bd">
            {Math.round(v * 100)}%
          </text>
        </g>
      ))}
      <line
        x1={sx(0.5)}
        y1={sy(0.5)}
        x2={sx(0.98)}
        y2={sy(0.98)}
        stroke="#8ea0bd"
        strokeDasharray="5 4"
        strokeWidth="1.5"
      />
      <polyline fill="none" stroke="#34d399" strokeWidth="2.6" points={pts} />
      {entries.map((e) => (
        <g key={e.nominal}>
          <circle cx={sx(e.nominal)} cy={sy(e.empirical)} r="4.5" fill="#34d399" />
          <text x={sx(e.nominal)} y={H - 10} textAnchor="middle" fontSize="10" fill="#8ea0bd">
            {Math.round(e.nominal * 100)}%
          </text>
          <text x={sx(e.nominal)} y={sy(e.empirical) - 9} textAnchor="middle" fontSize="10" fill="#e6edf7">
            {(e.empirical * 100).toFixed(1)}%
          </text>
        </g>
      ))}
    </svg>
  );
}

export function QuartileCoverageChart({ quartiles }) {
  if (!quartiles) return null;
  const adaptive = quartiles.adaptive || [];
  const fixed = quartiles.fixed_width || [];
  const labels = ["Q1 (Freshest)", "Q2", "Q3", "Q4 (Stalest)"];

  const W = 520;
  const H = 235;
  const pad = { top: 20, right: 20, bottom: 34, left: 48 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const yMin = 0.65;
  const yMax = 1.0;
  const sy = (v) => pad.top + ph - ((v - yMin) / (yMax - yMin)) * ph;
  const groupW = pw / 4;
  const barW = 28;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
      {[0.7, 0.8, 0.9, 1.0].map((v) => (
        <g key={v}>
          <line x1={pad.left} x2={W - pad.right} y1={sy(v)} y2={sy(v)} stroke="#23314d" strokeDasharray="3 3" />
          <text x={pad.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fill="#8ea0bd">
            {Math.round(v * 100)}%
          </text>
        </g>
      ))}
      <line
        x1={pad.left}
        x2={W - pad.right}
        y1={sy(0.9)}
        y2={sy(0.9)}
        stroke="#fbbf24"
        strokeWidth="1.5"
        strokeDasharray="5 4"
      />
      {labels.map((lbl, idx) => {
        const cx = pad.left + idx * groupW + groupW / 2;
        const aVal = adaptive[idx] ?? 0;
        const fVal = fixed[idx] ?? 0;
        const aY = sy(aVal);
        const fY = sy(fVal);
        return (
          <g key={lbl}>
            <rect x={cx - barW - 3} y={aY} width={barW} height={pad.top + ph - aY} rx="4" fill="#38bdf8" />
            <text x={cx - barW / 2 - 3} y={aY - 5} textAnchor="middle" fontSize="9.5" fill="#e6edf7">
              {(aVal * 100).toFixed(1)}
            </text>
            <rect x={cx + 3} y={fY} width={barW} height={pad.top + ph - fY} rx="4" fill="#fb7185" fillOpacity="0.82" />
            <text x={cx + barW / 2 + 3} y={fY - 5} textAnchor="middle" fontSize="9.5" fill="#fecdd3">
              {(fVal * 100).toFixed(1)}
            </text>
            <text x={cx} y={H - 10} textAnchor="middle" fontSize="10" fill="#8ea0bd">
              {lbl}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
