"""Open-Meteo weather collector for Jeruy deposit and Otmok mountain pass."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import numpy as np

from backend.config import HTTP_TIMEOUT_SEC, JERUY_COORDS, OTMOK_COORDS
from backend.ontology import sanitize_explanation

logger = logging.getLogger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DAILY_VARS = "temperature_2m_min,precipitation_sum,snowfall_sum,wind_gusts_10m_max"


def _score_jeruy_day(tmin: float, precip: float, snow: float, wind_ms: float) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    if tmin < -25.0:
        score -= 3.0
        reasons.append(f"экстремальный мороз {tmin:.1f} C")
    elif tmin < -20.0:
        score -= 1.5
        reasons.append(f"сильный мороз {tmin:.1f} C")

    if wind_ms > 18.0:
        score -= 1.5
        reasons.append(f"порывы ветра {wind_ms:.1f} м/с")

    if snow > 15.0 or precip > 20.0:
        score -= 1.0
        reasons.append(f"сильные осадки {max(snow, precip):.1f}")

    return float(np.clip(score, -5.0, 0.0)), reasons


def _score_otmok_day(tmin: float, precip: float, snow: float, wind_ms: float) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    snow_metric = max(snow, precip if tmin <= 0.5 else 0.0)

    if snow_metric > 20.0:
        score -= 4.0
        reasons.append(f"интенсивный снегопад ({snow_metric:.1f})")
    elif snow_metric > 10.0:
        score -= 2.0
        reasons.append(f"снегопад ({snow_metric:.1f})")

    if wind_ms > 18.0:
        score -= 1.0
        reasons.append(f"штормовой ветер {wind_ms:.1f} м/с")

    if tmin < -25.0:
        score -= 1.0
        reasons.append(f"мороз {tmin:.1f} C")

    return float(np.clip(score, -5.0, 0.0)), reasons


def _fetch_point_weather(
    lat: float,
    lon: float,
    days: int,
    indicator: str,
    location_label: str,
    is_pass: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    merged: dict[str, dict[str, float]] = {}

    now_utc = datetime.now(timezone.utc)
    archive_end = (now_utc - timedelta(days=2)).strftime("%Y-%m-%d")
    archive_start = (now_utc - timedelta(days=days + 2)).strftime("%Y-%m-%d")

    with httpx.Client(timeout=HTTP_TIMEOUT_SEC) as client:
        for url, params, label in (
            (
                OPEN_METEO_ARCHIVE_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": archive_start,
                    "end_date": archive_end,
                    "daily": DAILY_VARS,
                    "wind_speed_unit": "ms",
                    "timezone": "Asia/Bishkek",
                },
                "archive",
            ),
            (
                OPEN_METEO_FORECAST_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "past_days": 5,
                    "forecast_days": 3,
                    "daily": DAILY_VARS,
                    "wind_speed_unit": "ms",
                    "timezone": "Asia/Bishkek",
                },
                "forecast",
            ),
        ):
            try:
                resp = client.get(url, params=params)
                resp.raise_for_status()
                daily = resp.json().get("daily", {})
                dates = daily.get("time", [])
                tmins = daily.get("temperature_2m_min", [])
                precips = daily.get("precipitation_sum", [])
                snows = daily.get("snowfall_sum", [])
                winds = daily.get("wind_gusts_10m_max", [])
                for i, d_str in enumerate(dates):
                    tmin = float(tmins[i]) if i < len(tmins) and tmins[i] is not None else 0.0
                    precip = float(precips[i]) if i < len(precips) and precips[i] is not None else 0.0
                    snow = float(snows[i]) if i < len(snows) and snows[i] is not None else 0.0
                    wind = float(winds[i]) if i < len(winds) and winds[i] is not None else 0.0
                    if all(np.isfinite(x) for x in (tmin, precip, snow, wind)):
                        merged[str(d_str)[:10]] = {
                            "tmin": tmin,
                            "precip": precip,
                            "snow": snow,
                            "wind_ms": wind,
                        }
            except Exception as exc:
                msg = f"open-meteo {indicator} ({label}): {type(exc).__name__}: {exc}"
                logger.warning(msg)
                errors.append(msg)

    cutoff = (now_utc - timedelta(days=days)).strftime("%Y-%m-%d")
    today_plus_3 = (now_utc + timedelta(days=3)).strftime("%Y-%m-%d")

    rows: list[dict[str, Any]] = []
    for d_str in sorted(merged.keys()):
        if d_str < cutoff or d_str > today_plus_3:
            continue
        vals = merged[d_str]
        if is_pass:
            score, reasons = _score_otmok_day(vals["tmin"], vals["precip"], vals["snow"], vals["wind_ms"])
        else:
            score, reasons = _score_jeruy_day(vals["tmin"], vals["precip"], vals["snow"], vals["wind_ms"])

        reason_text = ", ".join(reasons) if reasons else "погодные условия в пределах нормы"
        explanation = sanitize_explanation(
            f"{location_label}: мин. {vals['tmin']:.1f} C, снег {vals['snow']:.1f} см, осадки {vals['precip']:.1f} мм, порывы ветра {vals['wind_ms']:.1f} м/с ({reason_text})."
        )
        rows.append(
            {
                "indicator": indicator,
                "date": d_str,
                "raw_value": round(vals["tmin"], 2),
                "meta": {
                    "lat": lat,
                    "lon": lon,
                    "tmin_c": round(vals["tmin"], 2),
                    "precip_mm": round(vals["precip"], 2),
                    "snow_cm": round(vals["snow"], 2),
                    "wind_gusts_ms": round(vals["wind_ms"], 2),
                    "unit": "C",
                },
                "normalized_score": round(score, 4),
                "explanation": explanation,
            }
        )
    return rows, errors


def collect_weather_macro(days: int = 45) -> dict[str, Any]:
    """Collect Open-Meteo weather data for Jeruy mine and Otmok pass."""
    jeruy_rows, jeruy_errs = _fetch_point_weather(
        lat=JERUY_COORDS[0],
        lon=JERUY_COORDS[1],
        days=days,
        indicator="weather_jeruy",
        location_label="Погода (рудник Джеруй)",
        is_pass=False,
    )
    otmok_rows, otmok_errs = _fetch_point_weather(
        lat=OTMOK_COORDS[0],
        lon=OTMOK_COORDS[1],
        days=days,
        indicator="weather_otmok",
        location_label="Погода (перевал Өтмөк)",
        is_pass=True,
    )
    return {"rows": jeruy_rows + otmok_rows, "errors": jeruy_errs + otmok_errs}
