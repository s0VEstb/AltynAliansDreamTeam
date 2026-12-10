"""USGS Earthquake API collector within 250 km radius of Jeruy."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import numpy as np

from backend.config import HTTP_TIMEOUT_SEC, JERUY_COORDS, USGS_MIN_MAGNITUDE, USGS_RADIUS_KM
from backend.ontology import sanitize_explanation

logger = logging.getLogger(__name__)

USGS_QUERY_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def score_earthquake(mag: float, dist_km: float) -> float:
    """Score seismic event on [-5.0, 0.0] based on magnitude and distance to Jeruy."""
    if mag >= 5.0 and dist_km < 100.0:
        return -5.0
    if mag >= 4.0:
        dist_factor = max(0.0, 1.0 - (dist_km / USGS_RADIUS_KM))
        mag_factor = min(1.0, (mag - 4.0) / 1.5)
        raw = -1.5 - 3.0 * (0.65 * dist_factor + 0.35 * mag_factor)
        return float(np.clip(raw, -5.0, -1.5))
    if mag >= 3.0 and dist_km < 100.0:
        return -0.75 if dist_km >= 50.0 else -1.0
    return 0.0


def collect_seismic_macro(days: int = 45) -> dict[str, Any]:
    """Collect USGS earthquakes around Jeruy and produce a daily series with 72h persistence."""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []

    now_utc = datetime.now(timezone.utc)
    start_dt = now_utc - timedelta(days=days + 3)
    params = {
        "format": "geojson",
        "starttime": start_dt.strftime("%Y-%m-%d"),
        "endtime": (now_utc + timedelta(days=1)).strftime("%Y-%m-%d"),
        "latitude": JERUY_COORDS[0],
        "longitude": JERUY_COORDS[1],
        "maxradiuskm": USGS_RADIUS_KM,
        "minmagnitude": USGS_MIN_MAGNITUDE,
    }

    events: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SEC) as client:
            resp = client.get(USGS_QUERY_URL, params=params)
            resp.raise_for_status()
        payload = resp.json()
        for feat in payload.get("features", []):
            props = feat.get("properties") or {}
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates") or []
            mag = props.get("mag")
            ts_ms = props.get("time")
            if mag is None or ts_ms is None or len(coords) < 2:
                continue
            lon, lat = float(coords[0]), float(coords[1])
            mag_f = float(mag)
            dist = haversine_km(JERUY_COORDS[0], JERUY_COORDS[1], lat, lon)
            ev_dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
            events.append(
                {
                    "date": ev_dt.strftime("%Y-%m-%d"),
                    "dt": ev_dt,
                    "mag": mag_f,
                    "dist_km": dist,
                    "place": str(props.get("place") or "Таласская область"),
                    "score": score_earthquake(mag_f, dist),
                }
            )
    except Exception as exc:
        msg = f"usgs earthquake api: {type(exc).__name__}: {exc}"
        logger.warning(msg)
        errors.append(msg)
        return {"rows": rows, "errors": errors}

    for offset in range(days, -1, -1):
        day_dt = (now_utc - timedelta(days=offset)).replace(hour=23, minute=59, second=59, microsecond=0)
        d_str = day_dt.strftime("%Y-%m-%d")
        active = [
            ev
            for ev in events
            if 0.0 <= (day_dt - ev["dt"]).total_seconds() / 3600.0 <= 72.0
        ]
        if active:
            worst = min(active, key=lambda e: e["score"])
            max_mag_ev = max(active, key=lambda e: e["mag"])
            score = float(worst["score"])
            raw_mag = float(max_mag_ev["mag"])
            expl = sanitize_explanation(
                f"Сейсмика USGS: за 72 ч до {d_str} зафиксировано событий {len(active)}, макс. M{max_mag_ev['mag']:.1f} на расстоянии {max_mag_ev['dist_km']:.0f} км от Джеруя."
            )
            meta = {
                "events_72h": len(active),
                "max_mag": round(max_mag_ev["mag"], 2),
                "nearest_km": round(min(e["dist_km"] for e in active), 1),
                "place": max_mag_ev["place"],
                "unit": "Mw",
            }
        else:
            score = 0.0
            raw_mag = 0.0
            expl = sanitize_explanation(
                f"Сейсмика USGS: за 72 ч до {d_str} в радиусе 250 км от Джеруя значимых толчков (M >= 3.0) не зафиксировано."
            )
            meta = {"events_72h": 0, "max_mag": 0.0, "unit": "Mw"}

        rows.append(
            {
                "indicator": "seismic_usgs",
                "date": d_str,
                "raw_value": raw_mag,
                "meta": meta,
                "normalized_score": round(score, 4),
                "explanation": expl,
            }
        )

    return {"rows": rows, "errors": errors}
