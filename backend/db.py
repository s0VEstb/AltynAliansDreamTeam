"""SQLite WAL storage, DDL initialization, snapshot bootstrap, and repositories."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from backend.config import get_settings

DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS raw_news (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        url_hash TEXT UNIQUE NOT NULL,
        url TEXT,
        title TEXT NOT NULL,
        text TEXT NOT NULL,
        source TEXT NOT NULL,
        lang TEXT DEFAULT 'ru',
        published_at TEXT NOT NULL,
        collected_at TEXT NOT NULL,
        cluster_id TEXT,
        is_canonical INTEGER DEFAULT 1
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS event_scores (
        cluster_id TEXT PRIMARY KEY,
        canonical_news_id INTEGER NOT NULL REFERENCES raw_news(id),
        title TEXT NOT NULL,
        text_excerpt TEXT NOT NULL,
        source TEXT NOT NULL,
        sources_count INTEGER NOT NULL DEFAULT 1,
        c_src REAL NOT NULL DEFAULT 1.0,
        published_at TEXT NOT NULL,
        is_relevant INTEGER NOT NULL,
        relevance_prob REAL NOT NULL,
        tone TEXT NOT NULL,
        cat_economic REAL NOT NULL,
        cat_political REAL NOT NULL,
        cat_social REAL NOT NULL,
        cat_technological REAL NOT NULL,
        cat_natural REAL NOT NULL,
        impact REAL NOT NULL,
        departments_json TEXT NOT NULL,
        explanation_local TEXT NOT NULL,
        explanation_llm TEXT,
        model_version TEXT NOT NULL,
        scored_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS macro_series (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        indicator TEXT NOT NULL,
        date TEXT NOT NULL,
        raw_value REAL,
        meta_json TEXT,
        normalized_score REAL NOT NULL,
        explanation TEXT NOT NULL,
        UNIQUE(indicator, date)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS index_snapshots (
        as_of_date TEXT PRIMARY KEY,
        index_value REAL NOT NULL,
        news_component REAL NOT NULL,
        macro_component REAL NOT NULL,
        tail_risk_triggered INTEGER NOT NULL,
        tail_risk_delta REAL NOT NULL,
        decomposition_json TEXT NOT NULL,
        category_summary_json TEXT NOT NULL,
        computed_at TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_raw_news_published ON raw_news(published_at);",
    "CREATE INDEX IF NOT EXISTS idx_raw_news_cluster ON raw_news(cluster_id);",
    "CREATE INDEX IF NOT EXISTS idx_event_scores_published ON event_scores(published_at);",
    "CREATE INDEX IF NOT EXISTS idx_macro_series_indicator_date ON macro_series(indicator, date);",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_url_hash(url: str | None, title: str = "", source: str = "", published_at: str = "") -> str:
    clean_url = (url or "").strip()
    if clean_url:
        key = clean_url
    else:
        key = f"{source.strip().lower()}|{published_at[:10]}|{title.strip().lower()}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    settings = get_settings()
    target = Path(db_path) if db_path is not None else settings.resolved_db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db(db_path: Path | str | None = None, bootstrap_from_snapshot: bool = True) -> Path:
    settings = get_settings()
    target = Path(db_path).resolve() if db_path is not None else settings.resolved_db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    snap = settings.resolved_snapshot_path

    if bootstrap_from_snapshot and snap.exists() and snap.resolve() != target:
        need_copy = not target.exists() or target.stat().st_size == 0
        if not need_copy:
            with get_connection(target) as tmp_conn:
                tbl = tmp_conn.execute(
                    "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='raw_news'"
                ).fetchone()[0]
                if tbl == 0:
                    need_copy = True
                else:
                    n_news = tmp_conn.execute("SELECT count(*) FROM raw_news").fetchone()[0]
                    n_macro = tmp_conn.execute("SELECT count(*) FROM macro_series").fetchone()[0]
                    if n_news == 0 and n_macro == 0:
                        need_copy = True
        if need_copy:
            shutil.copy2(snap, target)

    with get_connection(target) as conn:
        for stmt in DDL_STATEMENTS:
            conn.execute(stmt)
        conn.commit()
    return target


def export_snapshot(source_db: Path | str | None = None, snapshot_path: Path | str | None = None) -> Path:
    """Safely copy live WAL database into a self-contained SQLite snapshot file."""
    settings = get_settings()
    src_path = Path(source_db).resolve() if source_db is not None else settings.resolved_db_path
    dst_path = Path(snapshot_path).resolve() if snapshot_path is not None else settings.resolved_snapshot_path
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    if src_path == dst_path:
        with get_connection(src_path) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            conn.commit()
        return dst_path

    tmp_path = dst_path.with_suffix(".tmp.db")
    if tmp_path.exists():
        tmp_path.unlink()

    with sqlite3.connect(str(src_path)) as src_conn, sqlite3.connect(str(tmp_path)) as dst_conn:
        src_conn.backup(dst_conn)
        dst_conn.commit()

    tmp_path.replace(dst_path)
    return dst_path


def upsert_raw_news(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    inserted = 0
    now = utc_now_iso()
    for row in rows:
        title = str(row["title"]).strip()
        text = str(row.get("text") or title).strip()
        source = str(row.get("source") or "unknown").strip()
        published_at = str(row["published_at"]).strip()
        url = row.get("url")
        url_hash = str(row.get("url_hash") or compute_url_hash(url, title, source, published_at))
        lang = str(row.get("lang") or "ru")
        collected_at = str(row.get("collected_at") or now)
        cluster_id = row.get("cluster_id")
        is_canonical = int(row.get("is_canonical", 1))
        cur = conn.execute(
            """
            INSERT INTO raw_news (url_hash, url, title, text, source, lang, published_at, collected_at, cluster_id, is_canonical)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(url_hash) DO NOTHING
            """,
            (url_hash, url, title, text, source, lang, published_at, collected_at, cluster_id, is_canonical),
        )
        inserted += cur.rowcount
    conn.commit()
    return inserted


def get_raw_news(conn: sqlite3.Connection, since_iso: str | None = None) -> list[dict[str, Any]]:
    if since_iso:
        rows = conn.execute(
            "SELECT * FROM raw_news WHERE published_at >= ? ORDER BY published_at DESC",
            (since_iso,),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM raw_news ORDER BY published_at DESC").fetchall()
    return [dict(r) for r in rows]


def upsert_macro_series(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    affected = 0
    for row in rows:
        meta = row.get("meta_json")
        if meta is None and "meta" in row:
            meta = json.dumps(row["meta"], ensure_ascii=False)
        elif isinstance(meta, dict):
            meta = json.dumps(meta, ensure_ascii=False)
        cur = conn.execute(
            """
            INSERT INTO macro_series (indicator, date, raw_value, meta_json, normalized_score, explanation)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(indicator, date) DO UPDATE SET
                raw_value = excluded.raw_value,
                meta_json = excluded.meta_json,
                normalized_score = excluded.normalized_score,
                explanation = excluded.explanation
            """,
            (
                str(row["indicator"]),
                str(row["date"])[:10],
                None if row.get("raw_value") is None else float(row["raw_value"]),
                meta,
                float(row["normalized_score"]),
                str(row["explanation"]),
            ),
        )
        affected += cur.rowcount
    conn.commit()
    return affected


def get_macro_series(
    conn: sqlite3.Connection,
    indicator: str | None = None,
    since_date: str | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if indicator:
        clauses.append("indicator = ?")
        params.append(indicator)
    if since_date:
        clauses.append("date >= ?")
        params.append(since_date[:10])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = conn.execute(
        f"SELECT * FROM macro_series {where} ORDER BY date ASC",
        tuple(params),
    ).fetchall()
    return [dict(r) for r in rows]


def upsert_event_scores(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    affected = 0
    now = utc_now_iso()
    for row in rows:
        depts = row.get("departments_json")
        if depts is None:
            depts = json.dumps(row.get("departments", []), ensure_ascii=False)
        cur = conn.execute(
            """
            INSERT INTO event_scores (
                cluster_id, canonical_news_id, title, text_excerpt, source, sources_count, c_src,
                published_at, is_relevant, relevance_prob, tone,
                cat_economic, cat_political, cat_social, cat_technological, cat_natural,
                impact, departments_json, explanation_local, explanation_llm, model_version, scored_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cluster_id) DO UPDATE SET
                canonical_news_id = excluded.canonical_news_id,
                title = excluded.title,
                text_excerpt = excluded.text_excerpt,
                source = excluded.source,
                sources_count = excluded.sources_count,
                c_src = excluded.c_src,
                published_at = excluded.published_at,
                is_relevant = excluded.is_relevant,
                relevance_prob = excluded.relevance_prob,
                tone = excluded.tone,
                cat_economic = excluded.cat_economic,
                cat_political = excluded.cat_political,
                cat_social = excluded.cat_social,
                cat_technological = excluded.cat_technological,
                cat_natural = excluded.cat_natural,
                impact = excluded.impact,
                departments_json = excluded.departments_json,
                explanation_local = excluded.explanation_local,
                explanation_llm = excluded.explanation_llm,
                model_version = excluded.model_version,
                scored_at = excluded.scored_at
            """,
            (
                str(row["cluster_id"]),
                int(row["canonical_news_id"]),
                str(row["title"]),
                str(row["text_excerpt"]),
                str(row["source"]),
                int(row.get("sources_count", 1)),
                float(row.get("c_src", 1.0)),
                str(row["published_at"]),
                int(row["is_relevant"]),
                float(row["relevance_prob"]),
                str(row["tone"]),
                float(row["cat_economic"]),
                float(row["cat_political"]),
                float(row["cat_social"]),
                float(row["cat_technological"]),
                float(row["cat_natural"]),
                float(row["impact"]),
                str(depts),
                str(row["explanation_local"]),
                row.get("explanation_llm"),
                str(row.get("model_version", "contour1-v1")),
                str(row.get("scored_at") or now),
            ),
        )
        affected += cur.rowcount
    conn.commit()
    return affected


def upsert_index_snapshots(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    affected = 0
    now = utc_now_iso()
    for row in rows:
        decomp = row.get("decomposition_json")
        if not isinstance(decomp, str):
            decomp = json.dumps(decomp, ensure_ascii=False)
        cats = row.get("category_summary_json")
        if not isinstance(cats, str):
            cats = json.dumps(cats, ensure_ascii=False)
        cur = conn.execute(
            """
            INSERT INTO index_snapshots (
                as_of_date, index_value, news_component, macro_component,
                tail_risk_triggered, tail_risk_delta, decomposition_json,
                category_summary_json, computed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(as_of_date) DO UPDATE SET
                index_value = excluded.index_value,
                news_component = excluded.news_component,
                macro_component = excluded.macro_component,
                tail_risk_triggered = excluded.tail_risk_triggered,
                tail_risk_delta = excluded.tail_risk_delta,
                decomposition_json = excluded.decomposition_json,
                category_summary_json = excluded.category_summary_json,
                computed_at = excluded.computed_at
            """,
            (
                str(row["as_of_date"])[:10],
                float(row["index_value"]),
                float(row["news_component"]),
                float(row["macro_component"]),
                int(row["tail_risk_triggered"]),
                float(row["tail_risk_delta"]),
                decomp,
                cats,
                str(row.get("computed_at") or now),
            ),
        )
        affected += cur.rowcount
    conn.commit()
    return affected
