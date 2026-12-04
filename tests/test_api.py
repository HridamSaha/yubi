"""API invariant and edge-case tests for the FastAPI valuation service."""
from fastapi.testclient import TestClient

from illiquid.api import app

client = TestClient(app)


def test_health_and_metrics_endpoints():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["n_train"] == 6000
    assert body["n_cal"] == 2400

    m = client.get("/api/metrics")
    assert m.status_code == 200
    mb = m.json()
    assert mb["gbm"]["mae"] < mb["baseline"]["mae"]
    assert 0.87 <= mb["calibration"]["0.90"]["empirical"] <= 0.95


def test_predict_invariants_and_nested_fan():
    r = client.post(
        "/api/predict",
        json={
            "alpha": 0.10,
            "bonds": [
                {
                    "coupon": 6.0,
                    "maturity": 8.0,
                    "benchmark": 4.2,
                    "rating": 4,
                    "sector": 1,
                    "log_issue_size": 5.5,
                    "days_since_trade": 10.0,
                    "n_trades_90d": 5,
                },
                {
                    "coupon": 6.0,
                    "maturity": 8.0,
                    "benchmark": 4.2,
                    "rating": None,
                    "sector": None,
                    "log_issue_size": None,
                    "days_since_trade": 90.0,
                    "n_trades_90d": None,
                },
            ],
        },
    )
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2
    for p in preds:
        assert 0.0 <= p["lo"] <= p["point"] <= p["hi"]
        fan = p["fan"]
        assert fan["95%"]["lo"] <= fan["90%"]["lo"] <= fan["80%"]["lo"] <= fan["50%"]["lo"]
        assert fan["50%"]["hi"] <= fan["80%"]["hi"] <= fan["90%"]["hi"] <= fan["95%"]["hi"]


def test_predict_edge_cases_and_validation():
    empty = client.post("/api/predict", json={"alpha": 0.10, "bonds": []})
    assert empty.status_code == 200
    assert empty.json()["count"] == 0

    bad_alpha = client.post(
        "/api/predict",
        json={"alpha": 1.2, "bonds": [{"coupon": 5.0, "maturity": 5.0, "benchmark": 4.0}]},
    )
    assert bad_alpha.status_code == 422

    missing_req = client.post(
        "/api/predict",
        json={"alpha": 0.10, "bonds": [{"coupon": 5.0, "maturity": 5.0}]},
    )
    assert missing_req.status_code == 422


def test_curve_sweep_monotonic_and_adaptive():
    r = client.post(
        "/api/curve-sweep?alpha=0.10",
        json={
            "coupon": 5.5,
            "maturity": 10.0,
            "benchmark": 4.0,
            "rating": 5,
            "sector": 2,
            "log_issue_size": 5.2,
            "days_since_trade": 20.0,
            "n_trades_90d": 3,
        },
    )
    assert r.status_code == 200
    data = r.json()
    prices = [pt["point"] for pt in data["rate_sweep"]]
    assert all(prices[i] >= prices[i + 1] - 1e-6 for i in range(len(prices) - 1))
    widths = [pt["width"] for pt in data["staleness_sweep"]]
    assert widths[-1] > widths[0]


def test_shift_simulation_endpoint():
    r = client.post(
        "/api/simulate-shift",
        json={"rate_shift": 1.0, "stale_scale": 1.8, "recal_size": 400, "n_samples": 1200},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["coverage_90_no_recal"] >= 0.85
    assert body["coverage_90_recalibrated"] >= 0.85
