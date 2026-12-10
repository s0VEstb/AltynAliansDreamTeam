"""YFinance collector for XAU/USD (GC=F) and Brent crude oil (BZ=F)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from backend.ontology import sanitize_explanation

logger = logging.getLogger(__name__)


def _extract_close_series(df: pd.DataFrame, ticker: str) -> pd.Series:
    """Handle both flat and MultiIndex columns produced by yfinance."""
    if df is None or df.empty:
        return pd.Series(dtype=float)

    if isinstance(df.columns, pd.MultiIndex):
        if ("Close", ticker) in df.columns:
            series = df[("Close", ticker)]
        elif "Close" in df.columns.get_level_values(0):
            close_df = df["Close"]
            series = close_df.iloc[:, 0] if isinstance(close_df, pd.DataFrame) else close_df
        else:
            return pd.Series(dtype=float)
    else:
        if "Close" in df.columns:
            series = df["Close"]
        elif "Adj Close" in df.columns:
            series = df["Adj Close"]
        else:
            return pd.Series(dtype=float)

    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]

    series = pd.to_numeric(series, errors="coerce").dropna()
    series = series[np.isfinite(series)]
    return series


def _score_xau_usd(pct_vs_ma14: float) -> float:
    return float(np.clip((pct_vs_ma14 / 5.0) * 3.5, -5.0, 5.0))


def _score_brent_usd(pct_vs_ma14: float) -> float:
    return float(np.clip(-(pct_vs_ma14 / 7.0) * 3.0, -5.0, 5.0))


def _fetch_ticker_rows(
    ticker: str,
    indicator: str,
    days: int,
    label_ru: str,
    unit: str,
    positive_is_good_for_company: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    try:
        end_dt = datetime.now(timezone.utc) + timedelta(days=1)
        start_dt = end_dt - timedelta(days=days + 35)
        df = yf.download(
            ticker,
            start=start_dt.strftime("%Y-%m-%d"),
            end=end_dt.strftime("%Y-%m-%d"),
            interval="1d",
            progress=False,
            auto_adjust=True,
            threads=False,
        )
        close = _extract_close_series(df, ticker)
        if close.empty:
            errors.append(f"yfinance {ticker}: пустой ряд после фильтрации NaN")
            return rows, errors

        close.index = pd.to_datetime(close.index).tz_localize(None)
        close = close.sort_index()
        ma14 = close.rolling(window=14, min_periods=3).mean()

        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        for dt, val in close.items():
            date_str = dt.strftime("%Y-%m-%d")
            if date_str < cutoff:
                continue
            val_f = float(val)
            ma_val = float(ma14.loc[dt]) if np.isfinite(ma14.loc[dt]) else val_f
            pct = ((val_f - ma_val) / ma_val) * 100.0 if ma_val > 0 else 0.0
            if positive_is_good_for_company:
                score = _score_xau_usd(pct)
                effect = "поддерживает выручку" if pct >= 0 else "снижает экспортную маржу"
            else:
                score = _score_brent_usd(pct)
                effect = "удорожает ДТ для ДГУ и техники" if pct > 0 else "снижает давление на затраты ГСМ"

            explanation = sanitize_explanation(
                f"{label_ru}: {val_f:.2f} {unit} (отклонение {pct:+.2f}% к 14-дн среднему, {effect})."
            )
            rows.append(
                {
                    "indicator": indicator,
                    "date": date_str,
                    "raw_value": round(val_f, 4),
                    "meta": {
                        "ticker": ticker,
                        "ma14": round(ma_val, 4),
                        "pct_vs_14d_ma": round(pct, 4),
                        "unit": unit,
                    },
                    "normalized_score": round(score, 4),
                    "explanation": explanation,
                }
            )
    except Exception as exc:
        msg = f"yfinance {ticker}: {type(exc).__name__}: {exc}"
        logger.warning(msg)
        errors.append(msg)
    return rows, errors


def collect_yfinance_macro(days: int = 45) -> dict[str, Any]:
    """Collect daily XAU/USD (GC=F) and Brent (BZ=F) macro series."""
    all_rows: list[dict[str, Any]] = []
    all_errors: list[str] = []

    xau_rows, xau_errs = _fetch_ticker_rows(
        ticker="GC=F",
        indicator="xau_usd",
        days=days,
        label_ru="Мировая цена золота (GC=F)",
        unit="USD/oz",
        positive_is_good_for_company=True,
    )
    all_rows.extend(xau_rows)
    all_errors.extend(xau_errs)

    brent_rows, brent_errs = _fetch_ticker_rows(
        ticker="BZ=F",
        indicator="brent_usd",
        days=days,
        label_ru="Нефть Brent (прокси цены ДТ)",
        unit="USD/bbl",
        positive_is_good_for_company=False,
    )
    all_rows.extend(brent_rows)
    all_errors.extend(brent_errs)

    return {"rows": all_rows, "errors": all_errors}
