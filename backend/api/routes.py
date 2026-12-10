"""REST API routes implementing all 7 endpoints from TZ_AGENT.md."""

from __future__ import annotations

import csv
import io
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from backend.config import (
    INDEX_LAMBDA,
    INDEX_MACRO_WEIGHT,
    INDEX_NEWS_WEIGHT,
    INDEX_WINDOW_DAYS,
    MACRO_WEIGHTS,
    MODEL_VERSION,
    ROOT_DIR,
    TAIL_RISK_THRESHOLD,
    TAIL_RISK_WINDOW_HOURS,
    get_settings,
)
from backend.db import get_connection, get_macro_series, init_db, utc_now_iso
from backend.index.engine import compute_history, compute_index, simulate_event_impact
from backend.ml.inference import Level1Scorer
from backend.ontology import CATEGORY_IDS, DEPARTMENTS, RISK_CATEGORIES
from backend.schemas import (
    BatchEvaluateResponse,
    BatchEvaluateSummary,
    CategoryScores,
    EvaluateRequest,
    EvaluateResponse,
    EventScoreOut,
    EventsResponse,
    HealthResponse,
    IndexResponse,
    MetaResponse,
    RefreshResponse,
)

router = APIRouter(prefix="/api", tags=["altyn-index"])


def _get_scorer(request: Request) -> Level1Scorer:
    scorer = getattr(request.app.state, "scorer", None)
    if scorer is None:
        scorer = Level1Scorer()
        request.app.state.scorer = scorer
    return scorer


def _get_db_path(request: Request) -> Path:
    return getattr(request.app.state, "db_path", None) or get_settings().resolved_db_path


def _load_events_and_macro(db_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    with get_connection(db_path) as conn:
        events = [dict(r) for r in conn.execute("SELECT * FROM event_scores").fetchall()]
        macro = get_macro_series(conn)
    return events, macro


def _row_to_event_out(row: dict[str, Any], urls_by_cluster: dict[str, list[str]] | None = None) -> EventScoreOut:
    depts_raw = row.get("departments_json")
    if isinstance(row.get("departments"), list):
        depts = [str(d) for d in row["departments"]]
    elif isinstance(depts_raw, str) and depts_raw.strip():
        depts = [str(d) for d in json.loads(depts_raw)]
    else:
        depts = []

    cats_raw = row.get("categories")
    if isinstance(cats_raw, dict):
        cats = CategoryScores(**cats_raw)
    else:
        cats = CategoryScores(
            economic=float(row.get("cat_economic", 0.0)),
            political=float(row.get("cat_political", 0.0)),
            social=float(row.get("cat_social", 0.0)),
            technological=float(row.get("cat_technological", 0.0)),
            natural=float(row.get("cat_natural", 0.0)),
        )

    cid = str(row["cluster_id"])
    urls = row.get("source_urls") or (urls_by_cluster.get(cid, []) if urls_by_cluster else [])
    return EventScoreOut(
        cluster_id=cid,
        title=str(row["title"]),
        text_excerpt=str(row.get("text_excerpt", "")),
        source=str(row.get("source", "")),
        sources_count=int(row.get("sources_count", 1)),
        c_src=float(row.get("c_src", 1.0)),
        published_at=str(row["published_at"]),
        is_relevant=int(row["is_relevant"]),
        relevance_prob=float(row.get("relevance_prob", 0.0)),
        tone=str(row["tone"]),
        categories=cats,
        impact=float(row["impact"]),
        departments=depts,
        explanation=str(row.get("explanation_local") or row.get("explanation") or ""),
        explanation_llm=row.get("explanation_llm"),
        model_version=str(row.get("model_version", MODEL_VERSION)),
        source_urls=list(urls),
    )


@router.get("/health", response_model=HealthResponse)
def api_health(request: Request) -> HealthResponse:
    settings = get_settings()
    db_path = _get_db_path(request)
    init_db(db_path=db_path, bootstrap_from_snapshot=True)
    with get_connection(db_path) as conn:
        events_count = int(conn.execute("SELECT count(*) FROM event_scores").fetchone()[0])
        macro_count = int(conn.execute("SELECT count(*) FROM macro_series").fetchone()[0])
        last_ev = conn.execute("SELECT max(scored_at) FROM event_scores").fetchone()[0]
        last_snap = conn.execute("SELECT max(computed_at) FROM index_snapshots").fetchone()[0]

    model_ver = MODEL_VERSION
    scorer = getattr(request.app.state, "scorer", None)
    if scorer is not None:
        model_ver = scorer.model_version

    return HealthResponse(
        status="ok",
        offline_mode=settings.offline_mode,
        llm_enabled=bool(settings.use_llm and settings.gemini_api_key and not settings.offline_mode),
        model_version=model_ver,
        events_count=events_count,
        macro_count=macro_count,
        last_sync_at=last_snap or last_ev,
    )


@router.get("/index", response_model=IndexResponse)
def api_index(
    request: Request,
    days: int = Query(default=30, ge=1, le=90),
    offline: bool = Query(default=True),
    as_of: str | None = Query(default=None),
) -> IndexResponse:
    _ = offline  # Index endpoint always reads local DB deterministically without outbound HTTP calls
    db_path = _get_db_path(request)
    events, macro_rows = _load_events_and_macro(db_path)

    if as_of:
        ref_dt = datetime.fromisoformat(f"{as_of[:10]}T23:59:59+00:00")
    else:
        max_date = max((str(m.get("date", ""))[:10] for m in macro_rows if m.get("indicator") in ("xau_usd", "usd_kgs", "weather_jeruy")), default="")
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        anchor = min(today_utc, max_date) if max_date else today_utc
        ref_dt = datetime.fromisoformat(f"{anchor}T23:59:59+00:00")

    current = compute_index(events=events, macro_rows=macro_rows, as_of_dt=ref_dt)
    history = compute_history(events=events, macro_rows=macro_rows, days=days, end_dt=ref_dt)
    prev_val = history[-2]["index_value"] if len(history) >= 2 else current["current_index"]
    delta_24h = round(float(current["current_index"]) - float(prev_val), 4)

    return IndexResponse(
        as_of_date=current["as_of_date"],
        current_index=current["current_index"],
        delta_24h=delta_24h,
        news_component=current["news_component"],
        macro_component=current["macro_component"],
        status_badge=current["status_badge"],
        status_label=current["status_label"],
        tail_risk_guard=current["tail_risk_guard"],
        tail_risk_delta=current["tail_risk_delta"],
        clip_delta=current["clip_delta"],
        top_factors=current["top_factors"],
        other_factors_sum=current["other_factors_sum"],
        history=history,
        categories=current["categories"],
        macro_indicators=current["macro_indicators"],
    )


@router.get("/events", response_model=EventsResponse)
def api_events(
    request: Request,
    days: int = Query(default=30, ge=1, le=365),
    department: str = Query(default=""),
    category: str = Query(default=""),
    tone: str = Query(default=""),
    search: str = Query(default=""),
    sort: str = Query(default="abs_impact"),
    limit: int = Query(default=200, ge=1, le=1000),
    include_noise: bool = Query(default=False),
) -> EventsResponse:
    db_path = _get_db_path(request)
    cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")

    with get_connection(db_path) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM event_scores WHERE published_at >= ?",
                (cutoff_iso,),
            ).fetchall()
        ]
        url_rows = conn.execute(
            "SELECT cluster_id, url FROM raw_news WHERE cluster_id IS NOT NULL AND url IS NOT NULL"
        ).fetchall()

    urls_by_cluster: dict[str, list[str]] = {}
    for ur in url_rows:
        cid = str(ur["cluster_id"])
        u = str(ur["url"]).strip()
        if u:
            urls_by_cluster.setdefault(cid, [])
            if u not in urls_by_cluster[cid]:
                urls_by_cluster[cid].append(u)

    filtered: list[EventScoreOut] = []
    search_q = search.strip().lower()
    dept_q = department.strip()
    cat_q = category.strip()
    tone_q = tone.strip().lower()

    for r in rows:
        if not include_noise and int(r.get("is_relevant", 0)) != 1:
            continue
        ev = _row_to_event_out(r, urls_by_cluster)
        if dept_q and dept_q not in ev.departments:
            continue
        if cat_q and cat_q in CATEGORY_IDS and getattr(ev.categories, cat_q) < 1.0:
            continue
        if tone_q and ev.tone != tone_q:
            continue
        if search_q and search_q not in ev.title.lower() and search_q not in ev.text_excerpt.lower():
            continue
        filtered.append(ev)

    if sort == "date":
        filtered.sort(key=lambda e: e.published_at, reverse=True)
    elif sort == "impact":
        filtered.sort(key=lambda e: (e.impact, e.published_at))
    else:
        filtered.sort(key=lambda e: (abs(e.impact), e.published_at), reverse=True)

    critical_count = sum(1 for e in filtered if abs(e.impact) >= 4.0)
    return EventsResponse(
        total=len(filtered),
        critical_count=critical_count,
        items=filtered[:limit],
    )


@router.post("/evaluate", response_model=EvaluateResponse)
def api_evaluate(request: Request, payload: EvaluateRequest) -> EvaluateResponse:
    scorer = _get_scorer(request)
    settings = get_settings()
    use_llm = bool(payload.use_llm and not settings.offline_mode)
    pub_at = payload.published_at or utc_now_iso()

    t0 = time.perf_counter()
    scored = scorer.score_one(
        title=payload.title,
        text=payload.text,
        source=payload.source,
        published_at=pub_at,
        use_llm=use_llm,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ev_out = _row_to_event_out(scored)

    sim = {"index_before": None, "index_after": None, "index_delta": None}
    if payload.simulate_index:
        db_path = _get_db_path(request)
        events, macro_rows = _load_events_and_macro(db_path)
        sim_event = dict(scored)
        sim = simulate_event_impact(events=events, macro_rows=macro_rows, new_event=sim_event)

    return EvaluateResponse(
        event=ev_out,
        index_before=sim["index_before"],
        index_after=sim["index_after"],
        index_delta=sim["index_delta"],
        latency_ms=latency_ms,
    )


@router.post("/evaluate/batch", response_model=BatchEvaluateResponse)
async def api_evaluate_batch(request: Request) -> BatchEvaluateResponse:
    content_type = (request.headers.get("content-type") or "").lower()
    raw_items: list[dict[str, Any]] = []

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None:
            raise HTTPException(status_code=400, detail="Поле file не передано в multipart/form-data")
        raw_bytes = await upload.read()
        text_content = raw_bytes.decode("utf-8-sig")
        filename = (getattr(upload, "filename", "") or "").lower()
        if filename.endswith(".json") or filename.endswith(".jsonl") or text_content.lstrip().startswith(("[", "{")):
            stripped = text_content.lstrip()
            if stripped.startswith("["):
                raw_items = json.loads(stripped)
            else:
                raw_items = [json.loads(line) for line in text_content.splitlines() if line.strip()]
                if len(raw_items) == 1 and isinstance(raw_items[0], dict) and "items" in raw_items[0]:
                    raw_items = raw_items[0]["items"]
        else:
            reader = csv.DictReader(io.StringIO(text_content))
            for row in reader:
                if row.get("title"):
                    raw_items.append(
                        {
                            "title": row["title"],
                            "text": row.get("text") or row["title"],
                            "source": row.get("source") or "csv_upload",
                            "published_at": row.get("published_at") or utc_now_iso(),
                        }
                    )
    else:
        body = await request.json()
        if isinstance(body, list):
            raw_items = body
        elif isinstance(body, dict) and isinstance(body.get("items"), list):
            raw_items = body["items"]
        else:
            raise HTTPException(status_code=400, detail="Ожидается JSON-массив новостей или объект {items: [...]}")

    if not raw_items:
        raise HTTPException(status_code=400, detail="Передан пустой набор новостей")

    scorer = _get_scorer(request)
    normalized = [
        {
            "title": str(it.get("title", "")).strip(),
            "text": str(it.get("text") or it.get("title", "")).strip(),
            "source": str(it.get("source") or "batch"),
            "published_at": str(it.get("published_at") or utc_now_iso()),
        }
        for it in raw_items
        if str(it.get("title", "")).strip()
    ]
    scored = scorer.score_batch(normalized, use_llm=False)
    items_out = [_row_to_event_out(s) for s in scored]

    rel_count = sum(1 for e in items_out if e.is_relevant == 1)
    crit_count = sum(1 for e in items_out if abs(e.impact) >= 4.0)
    avg_imp = round(sum(e.impact for e in items_out) / max(1, len(items_out)), 4)
    dept_counts: dict[str, int] = {}
    for e in items_out:
        for d in e.departments:
            dept_counts[d] = dept_counts.get(d, 0) + 1

    return BatchEvaluateResponse(
        summary=BatchEvaluateSummary(
            total=len(items_out),
            relevant_count=rel_count,
            noise_count=len(items_out) - rel_count,
            critical_count=crit_count,
            avg_impact=avg_imp,
            department_counts=dict(sorted(dept_counts.items(), key=lambda kv: kv[1], reverse=True)),
        ),
        items=items_out,
    )


@router.post("/refresh", response_model=RefreshResponse)
def api_refresh(request: Request, offline: bool = Query(default=False)) -> RefreshResponse:
    settings = get_settings()
    db_path = _get_db_path(request)
    if offline or settings.offline_mode:
        events, macro_rows = _load_events_and_macro(db_path)
        idx = compute_index(events=events, macro_rows=macro_rows)
        return RefreshResponse(
            new_news=0,
            new_clusters=0,
            macro_updated=0,
            errors=["Автономный offline-режим: внешние запросы отключены, использован локальный snapshot."],
            current_index=idx["current_index"],
        )

    from backend.collectors.sync import sync_macro

    errors: list[str] = []
    macro_updated = 0
    with get_connection(db_path) as conn:
        macro_res = sync_macro(conn, days=45)
        macro_updated = int(macro_res.get("rows_upserted", 0))
        errors.extend(macro_res.get("errors", []))

    events, macro_rows = _load_events_and_macro(db_path)
    idx = compute_index(events=events, macro_rows=macro_rows)
    return RefreshResponse(
        new_news=0,
        new_clusters=0,
        macro_updated=macro_updated,
        errors=errors,
        current_index=idx["current_index"],
    )


@router.get("/meta", response_model=MetaResponse)
def api_meta() -> MetaResponse:
    settings = get_settings()
    prod_report = settings.resolved_processed_dir / "metrics_report.json"
    smoke_report = ROOT_DIR / "data" / "smoke" / "metrics_smoke.json"
    metrics_payload: dict[str, Any] = {}
    if prod_report.exists():
        metrics_payload = json.loads(prod_report.read_text(encoding="utf-8"))
        metrics_payload["is_smoke"] = False
    elif smoke_report.exists():
        metrics_payload = json.loads(smoke_report.read_text(encoding="utf-8"))
        metrics_payload["is_smoke"] = True

    return MetaResponse(
        departments=DEPARTMENTS,
        risk_categories=RISK_CATEGORIES,
        level2_weights={
            "news_weight": INDEX_NEWS_WEIGHT,
            "macro_weight": INDEX_MACRO_WEIGHT,
            "lambda": INDEX_LAMBDA,
            "window_days": INDEX_WINDOW_DAYS,
            "tail_risk_threshold": TAIL_RISK_THRESHOLD,
            "tail_risk_window_hours": TAIL_RISK_WINDOW_HOURS,
            "macro_weights": MACRO_WEIGHTS,
        },
        metrics_report=metrics_payload,
    )
