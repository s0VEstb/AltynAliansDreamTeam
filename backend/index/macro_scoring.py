"""Level 2 macro-block scoring (35% weight): XAU/USD, Energy/Diesel, Weather/Seismic, USD/KGS."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.config import MACRO_WEIGHTS, TAIL_RISK_WINDOW_HOURS
from backend.ontology import ENERGY_GRID_DGU_TERMS, sanitize_explanation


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


def _latest_row(
    by_indicator: dict[str, list[dict[str, Any]]],
    indicator: str,
    as_of_date: str,
) -> dict[str, Any] | None:
    candidates = [r for r in by_indicator.get(indicator, []) if str(r.get("date", ""))[:10] <= as_of_date]
    if not candidates:
        return None
    return max(candidates, key=lambda r: str(r.get("date", ""))[:10])


def _parse_meta(row: dict[str, Any] | None) -> dict[str, Any]:
    if not row:
        return {}
    meta = row.get("meta")
    if isinstance(meta, dict):
        return meta
    raw = row.get("meta_json")
    if isinstance(raw, str) and raw.strip():
        try:
            return json.loads(raw)
        except Exception:
            return {}
    return {}


def _extract_departments(ev: dict[str, Any]) -> list[str]:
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


def compute_grid_signal_72h(
    active_events: list[dict[str, Any]],
    as_of_dt: datetime,
) -> tuple[float, str | None]:
    """Worst negative grid/energy news impact <= -2 within 72h under 100% grid dependence (until 2028)."""
    worst = 0.0
    worst_title: str | None = None
    for ev in active_events:
        if int(ev.get("is_relevant", 0)) != 1:
            continue
        imp = float(ev.get("impact", 0.0))
        if imp > -2.0:
            continue
        pub_dt = _parse_iso_dt(str(ev.get("published_at", "")))
        age_hours = (as_of_dt - pub_dt).total_seconds() / 3600.0
        if age_hours < 0.0 or age_hours > TAIL_RISK_WINDOW_HOURS:
            continue
        depts = _extract_departments(ev)
        blob = f"{ev.get('title', '')} {ev.get('text_excerpt', ev.get('text', ''))}".lower()
        is_grid = ("energy_hpp" in depts) or any(t in blob for t in ENERGY_GRID_DGU_TERMS)
        if not is_grid:
            continue
        if imp < worst:
            worst = imp
            worst_title = str(ev.get("title", ""))[:90]
    return float(max(-5.0, min(0.0, worst))), worst_title


def compute_macro_block(
    macro_rows: list[dict[str, Any]],
    active_events: list[dict[str, Any]],
    as_of_date: str,
    as_of_dt: datetime | None = None,
) -> dict[str, Any]:
    """Compute weighted Level 2 macro component and exact additive contributions."""
    by_ind: dict[str, list[dict[str, Any]]] = {}
    for row in macro_rows:
        ind = str(row.get("indicator", ""))
        by_ind.setdefault(ind, []).append(row)

    ref_dt = as_of_dt or datetime.fromisoformat(f"{as_of_date}T23:59:59+00:00")

    # 1. XAU/USD (0.45)
    xau_row = _latest_row(by_ind, "xau_usd", as_of_date)
    xau_score = float(xau_row["normalized_score"]) if xau_row else 0.0
    xau_meta = _parse_meta(xau_row)

    # 2. Energy & Diesel (0.25) = 0.5 * Brent + 0.5 * 72h grid news signal
    brent_row = _latest_row(by_ind, "brent_usd", as_of_date)
    brent_score = float(brent_row["normalized_score"]) if brent_row else 0.0
    brent_meta = _parse_meta(brent_row)
    grid_score, grid_title = compute_grid_signal_72h(active_events, ref_dt)
    energy_score = max(-5.0, min(5.0, 0.5 * brent_score + 0.5 * grid_score))
    energy_expl = sanitize_explanation(
        (brent_row["explanation"] if brent_row else "Brent: нет свежих котировок.")
        + (
            f" Сигнал энергосети КР (72 ч): {grid_score:+.1f} ({grid_title})."
            if grid_score < 0
            else " Внешняя энергосеть КР за 72 ч без аварийных ограничений (собственная ГЭС в 2028 г.)."
        )
    )

    # 3. Weather + Seismic (0.15, asymmetric [-5, 0])
    jeruy_row = _latest_row(by_ind, "weather_jeruy", as_of_date)
    otmok_row = _latest_row(by_ind, "weather_otmok", as_of_date)
    seismic_row = _latest_row(by_ind, "seismic_usgs", as_of_date)

    j_score = float(jeruy_row["normalized_score"]) if jeruy_row else 0.0
    o_score = float(otmok_row["normalized_score"]) if otmok_row else 0.0
    s_score = float(seismic_row["normalized_score"]) if seismic_row else 0.0
    ws_score = max(-5.0, min(0.0, j_score + o_score + s_score))
    ws_expl_parts = [
        r["explanation"]
        for r in (jeruy_row, otmok_row, seismic_row)
        if r and r.get("explanation")
    ]
    ws_expl = sanitize_explanation(
        " ".join(ws_expl_parts) if ws_expl_parts else "Погода Джеруй/Өтмөк и сейсмика USGS в пределах нормы."
    )

    # 4. USD/KGS (0.15)
    usd_row = _latest_row(by_ind, "usd_kgs", as_of_date)
    usd_score = float(usd_row["normalized_score"]) if usd_row else 0.0
    usd_meta = _parse_meta(usd_row)

    # Optional reference indicators
    rub_row = _latest_row(by_ind, "rub_kgs", as_of_date)
    nbkr_rate_row = _latest_row(by_ind, "nbkr_rate", as_of_date)

    specs = [
        (
            "xau_usd",
            "Золото XAU/USD (GC=F)",
            MACRO_WEIGHTS["xau_usd"],
            xau_row["date"] if xau_row else as_of_date,
            xau_row.get("raw_value") if xau_row else None,
            "USD/oz",
            xau_score,
            sanitize_explanation(xau_row["explanation"] if xau_row else "Нет данных по XAU/USD."),
            xau_meta,
        ),
        (
            "energy_diesel",
            "Энергосеть КР и ДТ (Brent + 72 ч)",
            MACRO_WEIGHTS["energy_diesel"],
            brent_row["date"] if brent_row else as_of_date,
            brent_row.get("raw_value") if brent_row else None,
            "USD/bbl",
            energy_score,
            energy_expl,
            {**brent_meta, "brent_score": round(brent_score, 4), "grid_signal_72h": round(grid_score, 4)},
        ),
        (
            "weather_seismic",
            "Погода Джеруй/Өтмөк и USGS",
            MACRO_WEIGHTS["weather_seismic"],
            (otmok_row or jeruy_row or seismic_row or {}).get("date", as_of_date),
            _parse_meta(otmok_row).get("tmin_c"),
            "C (Өтмөк)",
            ws_score,
            ws_expl,
            {
                "jeruy_tmin": _parse_meta(jeruy_row).get("tmin_c"),
                "otmok_tmin": _parse_meta(otmok_row).get("tmin_c"),
                "otmok_snow_cm": _parse_meta(otmok_row).get("snow_cm"),
                "seismic_max_mag": _parse_meta(seismic_row).get("max_mag"),
            },
        ),
        (
            "usd_kgs",
            "Курс USD/KGS (НБКР)",
            MACRO_WEIGHTS["usd_kgs"],
            usd_row["date"] if usd_row else as_of_date,
            usd_row.get("raw_value") if usd_row else None,
            "сом",
            usd_score,
            sanitize_explanation(usd_row["explanation"] if usd_row else "Нет данных по USD/KGS."),
            usd_meta,
        ),
    ]

    indicators: list[dict[str, Any]] = []
    macro_component = 0.0
    for ind_id, name, weight, dt_str, raw_val, unit, sc, expl, meta in specs:
        macro_component += weight * sc
        contrib = 0.35 * weight * sc
        indicators.append(
            {
                "id": ind_id,
                "name": name,
                "weight": weight,
                "date": str(dt_str)[:10],
                "raw_value": raw_val,
                "unit": unit,
                "normalized_score": round(sc, 4),
                "contribution": contrib,
                "explanation": expl,
                "meta": meta,
            }
        )

    return {
        "macro_component": macro_component,
        "indicators": indicators,
        "reference": {
            "rub_kgs": rub_row.get("raw_value") if rub_row else None,
            "nbkr_rate": nbkr_rate_row.get("raw_value") if nbkr_rate_row else None,
        },
    }
