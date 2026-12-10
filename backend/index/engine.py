"""Level 2 Unified Index engine (65/35 news+macro, tail-risk guard, exact decomposition)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.config import (
    INDEX_LAMBDA,
    INDEX_MACRO_WEIGHT,
    INDEX_NEWS_WEIGHT,
    INDEX_WINDOW_DAYS,
    TAIL_RISK_THRESHOLD,
    TAIL_RISK_WINDOW_HOURS,
)
from backend.index.macro_scoring import compute_macro_block
from backend.ontology import CATEGORY_HALF_LIFE, CATEGORY_IDS, CATEGORY_MAP, CATEGORY_WEIGHTS


def _parse_iso_dt(value: str) -> datetime:
    s = (value or "").strip()
    if len(s) == 10:
        s += "T23:59:59+00:00"
    elif s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)


def _get_categories(ev: dict[str, Any]) -> dict[str, float]:
    if isinstance(ev.get("categories"), dict):
        return {c: float(ev["categories"].get(c, 0.0)) for c in CATEGORY_IDS}
    return {c: float(ev.get(f"cat_{c}", 0.0)) for c in CATEGORY_IDS}


def _get_departments(ev: dict[str, Any]) -> list[str]:
    depts = ev.get("departments")
    if isinstance(depts, list):
        return [str(d) for d in depts]
    raw = ev.get("departments_json")
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(d) for d in parsed]
        except Exception:
            pass
    return []


def compute_index(
    events: list[dict[str, Any]],
    macro_rows: list[dict[str, Any]],
    as_of_dt: datetime | None = None,
) -> dict[str, Any]:
    """Compute unified index [-5, +5] with exact additive decomposition and Tail-Risk Guard."""
    ref_dt = as_of_dt or datetime.now(timezone.utc)
    if ref_dt.tzinfo is None:
        ref_dt = ref_dt.replace(tzinfo=timezone.utc)
    as_of_date = ref_dt.strftime("%Y-%m-%d")

    weighted_events: list[dict[str, Any]] = []
    alpha_sum = 0.0
    numerator_sum = 0.0
    tail_risk_triggered = False

    # Category accumulators for the 5 Appendix-2 summaries
    cat_alpha_sum = {c: 0.0 for c in CATEGORY_IDS}
    cat_num_sum = {c: 0.0 for c in CATEGORY_IDS}
    cat_events_count = {c: 0 for c in CATEGORY_IDS}
    cat_dept_counts = {c: {} for c in CATEGORY_IDS}

    for ev in events:
        if int(ev.get("is_relevant", 0)) != 1:
            continue
        pub_dt = _parse_iso_dt(str(ev.get("published_at", "")))
        age_sec = (ref_dt - pub_dt).total_seconds()
        if age_sec < 0.0:
            continue
        delta_days = age_sec / 86400.0
        if delta_days > INDEX_WINDOW_DAYS:
            continue

        s_i = float(ev.get("impact", 0.0))
        if abs(s_i) < 1e-9:
            continue

        cats = _get_categories(ev)
        depts = _get_departments(ev)
        cat_sum = sum(cats.values())
        if cat_sum > 0.0:
            w_cat = sum(cats[c] * CATEGORY_WEIGHTS[c] for c in CATEGORY_IDS) / cat_sum
            t_half = sum(cats[c] * CATEGORY_HALF_LIFE[c] for c in CATEGORY_IDS) / cat_sum
        else:
            w_cat = 0.20
            t_half = 10.0

        c_src = float(ev.get("c_src", 1.0))
        decay = 0.5 ** (delta_days / max(0.5, t_half))
        alpha_i = (abs(s_i) ** 2) * w_cat * decay * c_src

        alpha_sum += alpha_i
        numerator_sum += alpha_i * s_i
        weighted_events.append(
            {
                "id": str(ev.get("cluster_id") or ev.get("id") or len(weighted_events)),
                "title": str(ev.get("title", "")),
                "impact": s_i,
                "alpha": alpha_i,
                "departments": depts,
                "published_at": str(ev.get("published_at", "")),
            }
        )

        if s_i <= TAIL_RISK_THRESHOLD and (age_sec / 3600.0) < TAIL_RISK_WINDOW_HOURS:
            tail_risk_triggered = True

        # Category summary accumulation
        for c in CATEGORY_IDS:
            c_val = cats[c]
            if c_val >= 1.0:
                cat_events_count[c] += 1
                c_alpha = (c_val / 5.0) * (abs(s_i) ** 2) * (0.5 ** (delta_days / CATEGORY_HALF_LIFE[c])) * c_src
                cat_alpha_sum[c] += c_alpha
                cat_num_sum[c] += c_alpha * s_i
                for d in depts:
                    cat_dept_counts[c][d] = cat_dept_counts[c].get(d, 0) + 1

    denom = alpha_sum + INDEX_LAMBDA
    news_component = (numerator_sum / denom) if denom > 0 else 0.0

    macro_block = compute_macro_block(
        macro_rows=macro_rows,
        active_events=events,
        as_of_date=as_of_date,
        as_of_dt=ref_dt,
    )
    macro_component = float(macro_block["macro_component"])

    i_raw = INDEX_NEWS_WEIGHT * news_component + INDEX_MACRO_WEIGHT * macro_component

    if tail_risk_triggered and i_raw > 0.0:
        i_after_guard = 0.0
        tail_risk_delta = -i_raw
    else:
        i_after_guard = i_raw
        tail_risk_delta = 0.0

    i_final = max(-5.0, min(5.0, i_after_guard))
    clip_delta = i_final - i_after_guard

    # Exact additive contributions
    factors: list[dict[str, Any]] = []
    for item in weighted_events:
        contrib = INDEX_NEWS_WEIGHT * ((item["alpha"] * item["impact"]) / denom)
        factors.append(
            {
                "id": item["id"],
                "kind": "event",
                "label": item["title"],
                "raw_score": round(item["impact"], 4),
                "contribution": contrib,
                "departments": item["departments"],
                "published_at": item["published_at"],
            }
        )

    for mind in macro_block["indicators"]:
        factors.append(
            {
                "id": f"macro_{mind['id']}",
                "kind": "macro",
                "label": mind["name"],
                "raw_score": mind["normalized_score"],
                "contribution": float(mind["contribution"]),
                "departments": [],
                "published_at": mind["date"],
            }
        )

    if abs(tail_risk_delta) > 1e-9:
        factors.append(
            {
                "id": "tail_risk_guard",
                "kind": "guard",
                "label": "Tail-Risk Guard (активное ЧП <= -4 за 72 ч)",
                "raw_score": round(tail_risk_delta, 4),
                "contribution": tail_risk_delta,
                "departments": [],
                "published_at": as_of_date,
            }
        )

    factors_sorted = sorted(factors, key=lambda f: abs(f["contribution"]), reverse=True)
    top_factors = factors_sorted[:10]
    top_sum = sum(f["contribution"] for f in top_factors)
    other_factors_sum = i_final - top_sum

    exact_sum = sum(f["contribution"] for f in factors) + clip_delta
    invariant_error = abs(exact_sum - i_final)
    if invariant_error > 1e-6:
        raise AssertionError(f"Decomposition invariant violated: diff={invariant_error}")

    if tail_risk_triggered or i_final <= -2.5:
        status_badge = "avariya"
        status_label = "Авария"
    elif i_final < 0.0:
        status_badge = "pending"
        status_label = "Требует оценки"
    else:
        status_badge = "norma"
        status_label = "Норма"

    categories_summary: list[dict[str, Any]] = []
    for c in CATEGORY_IDS:
        meta = CATEGORY_MAP[c]
        c_score = (cat_num_sum[c] / (cat_alpha_sum[c] + 1.0)) if cat_alpha_sum[c] > 0 else 0.0
        top_depts = [
            d
            for d, _ in sorted(cat_dept_counts[c].items(), key=lambda kv: kv[1], reverse=True)[:3]
        ]
        categories_summary.append(
            {
                "id": c,
                "name": str(meta["name"]),
                "weight": float(meta["weight"]),
                "half_life_days": float(meta["half_life_days"]),
                "score": round(float(max(-5.0, min(5.0, c_score))), 4),
                "events_count": cat_events_count[c],
                "top_departments": top_depts,
            }
        )

    macro_out = []
    for mind in macro_block["indicators"]:
        copy_m = dict(mind)
        copy_m["contribution"] = round(float(copy_m["contribution"]), 6)
        macro_out.append(copy_m)

    top_out = []
    for f in top_factors:
        copy_f = dict(f)
        copy_f["contribution"] = round(float(copy_f["contribution"]), 6)
        top_out.append(copy_f)

    return {
        "as_of_date": as_of_date,
        "current_index": round(float(i_final), 4),
        "raw_index": i_raw,
        "news_component": round(float(news_component), 4),
        "macro_component": round(float(macro_component), 4),
        "status_badge": status_badge,
        "status_label": status_label,
        "tail_risk_guard": bool(tail_risk_triggered),
        "tail_risk_delta": round(float(tail_risk_delta), 6),
        "clip_delta": round(float(clip_delta), 6),
        "top_factors": top_out,
        "other_factors_sum": round(float(other_factors_sum), 6),
        "categories": categories_summary,
        "macro_indicators": macro_out,
        "invariant_error": invariant_error,
    }


def compute_history(
    events: list[dict[str, Any]],
    macro_rows: list[dict[str, Any]],
    days: int = 30,
    end_dt: datetime | None = None,
) -> list[dict[str, Any]]:
    """Compute daily index trajectory over the past `days` days."""
    ref = end_dt or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)

    history: list[dict[str, Any]] = []
    for offset in range(days - 1, -1, -1):
        day_dt = (ref - timedelta(days=offset)).replace(hour=23, minute=59, second=59, microsecond=0)
        res = compute_index(events=events, macro_rows=macro_rows, as_of_dt=day_dt)
        history.append(
            {
                "date": res["as_of_date"],
                "index_value": res["current_index"],
                "news_component": res["news_component"],
                "macro_component": res["macro_component"],
                "tail_risk_triggered": res["tail_risk_guard"],
            }
        )
    return history


def simulate_event_impact(
    events: list[dict[str, Any]],
    macro_rows: list[dict[str, Any]],
    new_event: dict[str, Any],
    as_of_dt: datetime | None = None,
) -> dict[str, float]:
    """Simulate index before and after adding a single candidate event without persisting it."""
    before = compute_index(events=events, macro_rows=macro_rows, as_of_dt=as_of_dt)
    after = compute_index(events=list(events) + [new_event], macro_rows=macro_rows, as_of_dt=as_of_dt)
    b_val = float(before["current_index"])
    a_val = float(after["current_index"])
    return {
        "index_before": round(b_val, 4),
        "index_after": round(a_val, 4),
        "index_delta": round(a_val - b_val, 4),
    }
