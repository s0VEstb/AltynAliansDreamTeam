"""NBKR official XML collector (USD/KGS, RUB/KGS, policy rate) with historical FX series."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from backend.config import HTTP_TIMEOUT_SEC
from backend.ontology import sanitize_explanation

logger = logging.getLogger(__name__)

NBKR_DAILY_XML_URL = "https://www.nbkr.kg/XML/daily.xml"
NBKR_MAIN_URL = "https://www.nbkr.kg/index.jsp?lang=RUS"
CURRENCY_API_URL = "https://cdn.jsdelivr.net/npm/@fawazahmed0/currency-api@{date}/v1/currencies/usd.min.json"
FALLBACK_POLICY_RATE = 12.0


def _score_usd_kgs(pct_14d: float) -> float:
    """Moderate USD appreciation helps gold exporter; sharp volatility hurts spare-parts imports."""
    if 0.0 < pct_14d <= 3.0:
        score = (pct_14d / 3.0) * 1.5
    elif abs(pct_14d) > 3.0:
        excess = abs(pct_14d) - 3.0
        score = -min(3.0, 0.8 + (excess / 4.0) * 2.2)
    else:
        score = max(-1.0, (pct_14d / 3.0) * 1.0)
    return float(np.clip(score, -5.0, 5.0))


def _fetch_nbkr_daily_xml() -> tuple[str | None, dict[str, float], list[str]]:
    errors: list[str] = []
    rates: dict[str, float] = {}
    date_iso: str | None = None
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SEC, follow_redirects=True) as client:
            resp = client.get(NBKR_DAILY_XML_URL)
            resp.raise_for_status()
        root = ET.fromstring(resp.text)
        raw_date = root.attrib.get("Date", "").strip()
        if raw_date:
            date_iso = datetime.strptime(raw_date, "%d.%m.%Y").strftime("%Y-%m-%d")
        for cur in root.findall("Currency"):
            iso_code = cur.attrib.get("ISOCode", "").strip().upper()
            val_node = cur.find("Value")
            nom_node = cur.find("Nominal")
            if val_node is None or not val_node.text:
                continue
            val = float(val_node.text.strip().replace(",", "."))
            nominal = float(nom_node.text.strip().replace(",", ".")) if (nom_node is not None and nom_node.text) else 1.0
            if nominal > 0 and np.isfinite(val):
                rates[iso_code] = val / nominal
    except Exception as exc:
        msg = f"nbkr daily.xml: {type(exc).__name__}: {exc}"
        logger.warning(msg)
        errors.append(msg)
    return date_iso, rates, errors


def _fetch_nbkr_policy_rate() -> tuple[float, str, str | None]:
    """Fetch NBKR policy rate from the official website or fall back safely."""
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SEC, follow_redirects=True) as client:
            resp = client.get(NBKR_MAIN_URL)
            resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        text = soup.get_text(" ", strip=True)
        match = re.search(
            r"Учетная\s+ставка.{0,90}?(\d{1,2}(?:[.,]\d{1,2})?)\s*%",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            rate = float(match.group(1).replace(",", "."))
            if 1.0 <= rate <= 35.0:
                return rate, "nbkr_web", None
        return FALLBACK_POLICY_RATE, "fallback", "nbkr policy rate: не найден паттерн на главной странице, использован fallback"
    except Exception as exc:
        return FALLBACK_POLICY_RATE, "fallback", f"nbkr policy rate fallback: {type(exc).__name__}: {exc}"


def _fetch_currency_api_history(days: int) -> tuple[dict[str, tuple[float, str]], dict[str, float]]:
    """Fetch historical USD/KGS and RUB/KGS series from open CDN currency archive."""
    usd_map: dict[str, tuple[float, str]] = {}
    rub_map: dict[str, float] = {}
    now_utc = datetime.now(timezone.utc)
    dates = [(now_utc - timedelta(days=offset)).strftime("%Y-%m-%d") for offset in range(days + 15, -1, -1)]

    def _get_one(d_str: str) -> tuple[str, float | None, float | None]:
        with httpx.Client(timeout=5.0, follow_redirects=True) as client:
            resp = client.get(CURRENCY_API_URL.format(date=d_str))
            if resp.status_code != 200:
                return d_str, None, None
            usd_block = resp.json().get("usd", {})
            kgs = usd_block.get("kgs")
            rub = usd_block.get("rub")
            usd_kgs = float(kgs) if kgs is not None and 50.0 < float(kgs) < 150.0 else None
            rub_kgs = float(kgs) / float(rub) if (kgs is not None and rub is not None and float(rub) > 0) else None
            return d_str, usd_kgs, rub_kgs

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_get_one, d) for d in dates]
        for fut in as_completed(futures):
            try:
                d_str, usd_kgs, rub_kgs = fut.result()
                if usd_kgs is not None and np.isfinite(usd_kgs):
                    usd_map[d_str] = (usd_kgs, "fx_history_cdn")
                if rub_kgs is not None and np.isfinite(rub_kgs):
                    rub_map[d_str] = rub_kgs
            except Exception:
                continue

    return usd_map, rub_map


def collect_nbkr_macro(days: int = 45) -> dict[str, Any]:
    """Collect USD/KGS, RUB/KGS, and NBKR policy rate."""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []

    nbkr_date, nbkr_rates, xml_errs = _fetch_nbkr_daily_xml()
    errors.extend(xml_errs)
    today_iso = nbkr_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    usd_map, rub_map = _fetch_currency_api_history(days=days)
    if "USD" in nbkr_rates and 50.0 < nbkr_rates["USD"] < 150.0:
        usd_map[today_iso] = (float(nbkr_rates["USD"]), "nbkr_daily_xml")
    if "RUB" in nbkr_rates:
        rub_map[today_iso] = float(nbkr_rates["RUB"])

    if usd_map:
        ordered_dates = sorted(usd_map.keys())
        s_usd = pd.Series([usd_map[d][0] for d in ordered_dates], index=pd.to_datetime(ordered_dates))
        ma14 = s_usd.rolling(window=14, min_periods=3).mean()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        for dt, val in s_usd.items():
            d_str = dt.strftime("%Y-%m-%d")
            if d_str < cutoff:
                continue
            val_f = float(val)
            ma_val = float(ma14.loc[dt]) if np.isfinite(ma14.loc[dt]) else val_f
            pct = ((val_f - ma_val) / ma_val) * 100.0 if ma_val > 0 else 0.0
            score = _score_usd_kgs(pct)
            src = usd_map[d_str][1]
            rows.append(
                {
                    "indicator": "usd_kgs",
                    "date": d_str,
                    "raw_value": round(val_f, 4),
                    "meta": {
                        "source": src,
                        "ma14": round(ma_val, 4),
                        "pct_vs_14d_ma": round(pct, 4),
                        "unit": "KGS/USD",
                    },
                    "normalized_score": round(score, 4),
                    "explanation": sanitize_explanation(
                        f"Курс USD/KGS: {val_f:.2f} сом (изменение {pct:+.2f}% к 14-дн среднему, источник {src})."
                    ),
                }
            )
    else:
        errors.append("usd_kgs: не удалось получить ни исторический ряд, ни курс НБКР")

    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    for d_str in sorted(rub_map.keys()):
        if d_str < cutoff:
            continue
        rub_val = float(rub_map[d_str])
        src = "nbkr_daily_xml" if d_str == today_iso and "RUB" in nbkr_rates else "fx_history_cdn"
        rows.append(
            {
                "indicator": "rub_kgs",
                "date": d_str,
                "raw_value": round(rub_val, 4),
                "meta": {"source": src, "unit": "KGS/RUB"},
                "normalized_score": 0.0,
                "explanation": sanitize_explanation(
                    f"Курс RUB/KGS ({src}): {rub_val:.4f} сом."
                ),
            }
        )

    policy_rate, rate_source, rate_err = _fetch_nbkr_policy_rate()
    if rate_err:
        logger.info(rate_err)
    rows.append(
        {
            "indicator": "nbkr_rate",
            "date": today_iso,
            "raw_value": round(policy_rate, 2),
            "meta": {"source": rate_source, "unit": "%"},
            "normalized_score": 0.0,
            "explanation": sanitize_explanation(
                f"Учётная ставка НБКР: {policy_rate:.2f}% ({rate_source})."
            ),
        }
    )

    return {"rows": rows, "errors": errors}
