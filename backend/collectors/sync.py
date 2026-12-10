"""Orchestrator for macro collection, optional news JSONL import, and snapshot export."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from backend.collectors.macro_nbkr import collect_nbkr_macro
from backend.collectors.macro_seismic import collect_seismic_macro
from backend.collectors.macro_weather import collect_weather_macro
from backend.collectors.macro_yfinance import collect_yfinance_macro
from backend.db import (
    export_snapshot,
    get_connection,
    init_db,
    upsert_macro_series,
    upsert_raw_news,
)

logger = logging.getLogger(__name__)


def import_raw_news_jsonl(conn: sqlite3.Connection, jsonl_path: Path | str) -> int:
    """Import raw news records produced by collector/colleague from a JSONL file."""
    path = Path(jsonl_path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not item.get("title") or not item.get("published_at"):
                continue
            records.append(item)
    return upsert_raw_news(conn, records)


def sync_macro(conn: sqlite3.Connection, days: int = 45) -> dict[str, Any]:
    """Run all macro collectors and persist series into SQLite."""
    total_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    for collector in (
        collect_yfinance_macro,
        collect_nbkr_macro,
        collect_weather_macro,
        collect_seismic_macro,
    ):
        res = collector(days=days)
        total_rows.extend(res.get("rows", []))
        errors.extend(res.get("errors", []))

    affected = upsert_macro_series(conn, total_rows)
    by_indicator: dict[str, int] = {}
    for row in total_rows:
        ind = str(row["indicator"])
        by_indicator[ind] = by_indicator.get(ind, 0) + 1

    return {
        "rows_collected": len(total_rows),
        "rows_upserted": affected,
        "by_indicator": by_indicator,
        "errors": errors,
    }


def sync_all(
    days: int = 45,
    import_news_path: str | None = None,
    do_export_snapshot: bool = False,
    db_path: str | None = None,
    skip_macro: bool = False,
) -> dict[str, Any]:
    """Initialize DB, import optional news JSONL, collect macro indicators, and export snapshot."""
    target_db = init_db(db_path=db_path, bootstrap_from_snapshot=True)
    summary: dict[str, Any] = {"db_path": str(target_db), "news_imported": 0}

    with get_connection(target_db) as conn:
        if import_news_path:
            summary["news_imported"] = import_raw_news_jsonl(conn, import_news_path)
        if not skip_macro:
            macro_res = sync_macro(conn, days=days)
            summary["macro"] = macro_res

    if do_export_snapshot:
        snap = export_snapshot(source_db=target_db)
        summary["snapshot_path"] = str(snap)

    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Sync macro indicators and optional news JSONL.")
    parser.add_argument("--days", type=int, default=45, help="History window in days.")
    parser.add_argument("--import-news", type=str, default=None, help="Path to raw news JSONL.")
    parser.add_argument("--skip-macro", action="store_true", help="Skip collecting macro indicators.")
    parser.add_argument("--export-snapshot", action="store_true", help="Export SQLite snapshot after sync.")
    parser.add_argument("--db", type=str, default=None, help="Override working SQLite DB path.")
    args = parser.parse_args()

    result = sync_all(
        days=args.days,
        import_news_path=args.import_news,
        do_export_snapshot=args.export_snapshot,
        db_path=args.db,
        skip_macro=args.skip_macro,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
