"""Batch cluster deduplication, Level 1 scoring, and Level 2 history materialization."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from backend.config import ROOT_DIR, get_settings
from backend.db import (
    export_snapshot,
    get_connection,
    get_macro_series,
    init_db,
    upsert_event_scores,
    upsert_index_snapshots,
    utc_now_iso,
)
from backend.index.engine import compute_index
from backend.ml.features import encode_passages, get_embedding_model
from backend.ml.inference import Level1Scorer
from backend.ml.preprocess import clean_text, cluster_duplicates

logger = logging.getLogger(__name__)


def populate_database(
    days: int = 35,
    db_path: str | None = None,
    do_export_snapshot: bool = False,
) -> dict[str, Any]:
    """Deduplicate raw_news, score canonical clusters via Level 1, and build daily index snapshots."""
    target_db = init_db(db_path=db_path, bootstrap_from_snapshot=True)
    now_utc = datetime.now(timezone.utc)
    cutoff_news = (now_utc - timedelta(days=days + 30)).strftime("%Y-%m-%dT00:00:00Z")

    with get_connection(target_db) as conn:
        raw_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM raw_news WHERE published_at >= ? ORDER BY published_at ASC",
                (cutoff_news,),
            ).fetchall()
        ]
        macro_rows = get_macro_series(conn)

        scored_count = 0
        relevant_count = 0
        critical_count = 0
        canonical_count = 0

        if raw_rows:
            passages = [
                f"{clean_text(str(r['title']))}. {clean_text(str(r['text']))[:1500]}"
                for r in raw_rows
            ]
            emb_model = get_embedding_model()
            v_news = encode_passages(passages, model=emb_model)
            for idx, r in enumerate(raw_rows):
                r["_emb_idx"] = idx
            clustered = cluster_duplicates(raw_rows, embeddings=v_news, window_hours=48.0)

            conn.execute("DELETE FROM event_scores")
            conn.execute("UPDATE raw_news SET cluster_id = NULL, is_canonical = 1")

            for item in clustered:
                conn.execute(
                    "UPDATE raw_news SET cluster_id = ?, is_canonical = ? WHERE id = ?",
                    (item["cluster_id"], int(item["is_canonical"]), int(item["id"])),
                )
            conn.commit()

            canonical_items = [it for it in clustered if int(it["is_canonical"]) == 1]
            canonical_count = len(canonical_items)
            canon_embs = v_news[[int(it["_emb_idx"]) for it in canonical_items]]

            scorer = Level1Scorer()
            scored_items = scorer.score_batch(canonical_items, use_llm=False, precomputed_embeddings=canon_embs)

            db_scores: list[dict[str, Any]] = []
            for item, sc in zip(canonical_items, scored_items):
                cats = sc["categories"]
                db_scores.append(
                    {
                        "cluster_id": sc["cluster_id"],
                        "canonical_news_id": int(item["id"]),
                        "title": sc["title"],
                        "text_excerpt": sc["text_excerpt"],
                        "source": sc["source"],
                        "sources_count": sc["sources_count"],
                        "c_src": sc["c_src"],
                        "published_at": sc["published_at"],
                        "is_relevant": sc["is_relevant"],
                        "relevance_prob": sc["relevance_prob"],
                        "tone": sc["tone"],
                        "cat_economic": cats["economic"],
                        "cat_political": cats["political"],
                        "cat_social": cats["social"],
                        "cat_technological": cats["technological"],
                        "cat_natural": cats["natural"],
                        "impact": sc["impact"],
                        "departments": sc["departments"],
                        "explanation_local": sc["explanation"],
                        "explanation_llm": sc.get("explanation_llm"),
                        "model_version": sc["model_version"],
                        "scored_at": sc["scored_at"],
                    }
                )
                if sc["is_relevant"] == 1:
                    relevant_count += 1
                if abs(float(sc["impact"])) >= 4.0:
                    critical_count += 1

            upsert_event_scores(conn, db_scores)
            scored_count = len(db_scores)

        all_events = [dict(r) for r in conn.execute("SELECT * FROM event_scores").fetchall()]

        snapshots: list[dict[str, Any]] = []
        latest_res: dict[str, Any] | None = None
        for offset in range(days - 1, -1, -1):
            day_dt = (now_utc - timedelta(days=offset)).replace(hour=23, minute=59, second=59, microsecond=0)
            res = compute_index(events=all_events, macro_rows=macro_rows, as_of_dt=day_dt)
            latest_res = res
            snapshots.append(
                {
                    "as_of_date": res["as_of_date"],
                    "index_value": res["current_index"],
                    "news_component": res["news_component"],
                    "macro_component": res["macro_component"],
                    "tail_risk_triggered": 1 if res["tail_risk_guard"] else 0,
                    "tail_risk_delta": res["tail_risk_delta"],
                    "decomposition_json": {
                        "top_factors": res["top_factors"],
                        "other_factors_sum": res["other_factors_sum"],
                        "macro_indicators": res["macro_indicators"],
                    },
                    "category_summary_json": res["categories"],
                    "computed_at": utc_now_iso(),
                }
            )
        upsert_index_snapshots(conn, snapshots)

    out: dict[str, Any] = {
        "db_path": str(target_db),
        "raw_news_processed": len(raw_rows),
        "canonical_clusters": canonical_count,
        "event_scores_written": scored_count,
        "relevant_events": relevant_count,
        "critical_events": critical_count,
        "index_snapshots_written": len(snapshots),
        "latest_index": latest_res["current_index"] if latest_res else 0.0,
        "latest_status": latest_res["status_label"] if latest_res else "Норма",
        "latest_invariant_error": latest_res["invariant_error"] if latest_res else 0.0,
    }
    if do_export_snapshot:
        snap = export_snapshot(source_db=target_db)
        out["snapshot_path"] = str(snap)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Cluster raw news, score Level 1, and materialize index snapshots.")
    parser.add_argument("--days", type=int, default=35)
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--export-snapshot", action="store_true")
    args = parser.parse_args()

    res = populate_database(days=args.days, db_path=args.db, do_export_snapshot=args.export_snapshot)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
