"""Math, stress, Tail-Risk Guard, decay, and exact additive decomposition tests for Level 2."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from backend.index.engine import compute_index


def _ev(
    cid: str,
    impact: float,
    hours_ago: float,
    cats: dict[str, float] | None = None,
    c_src: float = 1.0,
    depts: list[str] | None = None,
    ref_dt: datetime | None = None,
) -> dict:
    base = ref_dt or datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    pub = (base - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "cluster_id": cid,
        "title": f"Event {cid}",
        "is_relevant": 1,
        "impact": impact,
        "c_src": c_src,
        "published_at": pub,
        "categories": cats or {"economic": 3.0, "political": 0.0, "social": 0.0, "technological": 3.0, "natural": 0.0},
        "departments": depts or ["mine"],
    }


def test_single_minus_five_outweighs_ten_plus_ones() -> None:
    ref = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    events = [_ev(f"pos_{i}", 1.0, 2.0, ref_dt=ref) for i in range(10)]
    events.append(_ev("crit_neg", -5.0, 2.0, ref_dt=ref))

    res = compute_index(events=events, macro_rows=[], as_of_dt=ref)
    assert res["news_component"] < 0.0
    assert res["current_index"] < 0.0
    assert res["tail_risk_guard"] is True
    assert res["status_badge"] == "avariya"
    assert res["invariant_error"] <= 1e-6


def test_tail_risk_guard_caps_positive_macro_and_preserves_decomposition() -> None:
    ref = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    as_of_date = ref.strftime("%Y-%m-%d")
    events = [
        _ev("pos_big", 3.5, 6.0, ref_dt=ref),
        _ev("crit_48h", -4.2, 48.0, cats={"economic": 2.0, "political": 0.0, "social": 0.0, "technological": 5.0, "natural": 0.0}, ref_dt=ref),
    ]
    macro = [
        {"indicator": "xau_usd", "date": as_of_date, "raw_value": 4000.0, "normalized_score": 5.0, "explanation": "Gold up"},
        {"indicator": "brent_usd", "date": as_of_date, "raw_value": 70.0, "normalized_score": 5.0, "explanation": "Brent down"},
        {"indicator": "usd_kgs", "date": as_of_date, "raw_value": 89.0, "normalized_score": 1.5, "explanation": "USD up"},
        {"indicator": "weather_jeruy", "date": as_of_date, "raw_value": -5.0, "normalized_score": 0.0, "explanation": "OK"},
        {"indicator": "weather_otmok", "date": as_of_date, "raw_value": -8.0, "normalized_score": 0.0, "explanation": "OK"},
        {"indicator": "seismic_usgs", "date": as_of_date, "raw_value": 0.0, "normalized_score": 0.0, "explanation": "OK"},
    ]
    res = compute_index(events=events, macro_rows=macro, as_of_dt=ref)
    assert res["raw_index"] > 0.0
    assert res["tail_risk_guard"] is True
    assert res["current_index"] == 0.0
    assert res["status_badge"] == "avariya"
    assert res["tail_risk_delta"] < 0.0
    assert res["invariant_error"] <= 1e-6

    total_factors = sum(f["contribution"] for f in res["top_factors"]) + res["other_factors_sum"]
    assert abs(total_factors - res["current_index"]) <= 1e-4


def test_half_life_decay_and_30_day_cutoff() -> None:
    ref = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    natural_ev = _ev("nat", -3.0, hours_ago=120.0, cats={"economic": 0, "political": 0, "social": 0, "technological": 0, "natural": 4.0}, ref_dt=ref)
    political_ev = _ev("pol", -3.0, hours_ago=120.0, cats={"economic": 0, "political": 4.0, "social": 0, "technological": 0, "natural": 0}, ref_dt=ref)
    expired_ev = _ev("old", -5.0, hours_ago=31 * 24.0, ref_dt=ref)

    r_nat = compute_index(events=[natural_ev], macro_rows=[], as_of_dt=ref)
    r_pol = compute_index(events=[political_ev], macro_rows=[], as_of_dt=ref)
    r_old = compute_index(events=[expired_ev], macro_rows=[], as_of_dt=ref)

    assert abs(r_pol["news_component"]) > abs(r_nat["news_component"])
    assert r_old["news_component"] == 0.0
