"""Text normalization, pymorphy3 lemmatization, and 48h news deduplication."""

from __future__ import annotations

import hashlib
import html
import math
import re
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

import numpy as np
import pymorphy3
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.ontology import normalize_pass_display

_MORPH: pymorphy3.MorphAnalyzer | None = None
_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁөүңӨҮҢ0-9\-]{2,}")
_WS_RE = re.compile(r"\s+")
_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")


def get_morph() -> pymorphy3.MorphAnalyzer:
    global _MORPH
    if _MORPH is None:
        _MORPH = pymorphy3.MorphAnalyzer()
    return _MORPH


def clean_text(text: str) -> str:
    """Strip HTML tags, entities, and extra whitespace."""
    if not text:
        return ""
    unescaped = html.unescape(str(text))
    if "<" in unescaped and ">" in unescaped:
        unescaped = BeautifulSoup(unescaped, "html.parser").get_text(" ")
    cleaned = unescaped.replace("\u00a0", " ").replace("«", '"').replace("»", '"')
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


@lru_cache(maxsize=50000)
def lemmatize_token(token: str) -> str:
    """Lemmatize Russian tokens via pymorphy3; keep English/Kyrgyz tokens lowercased."""
    tok = token.lower().strip("-")
    if not tok:
        return ""
    if _CYRILLIC_RE.search(tok) and not any(ch in tok for ch in ("ө", "ү", "ң")):
        return get_morph().parse(tok)[0].normal_form
    return tok


def tokenize_and_lemmatize(text: str) -> tuple[list[str], list[str]]:
    """Return lowercased raw tokens and lemmatized tokens."""
    cleaned = clean_text(text).lower()
    raw_tokens = _TOKEN_RE.findall(cleaned)
    lemmas = [lemmatize_token(tok) for tok in raw_tokens if lemmatize_token(tok)]
    return raw_tokens, lemmas


def compute_c_src(sources_count: int) -> float:
    """Confirmation multiplier C_src = min(1.15, 1 + 0.05 * ln(sources_count))."""
    n = max(1, int(sources_count))
    return float(min(1.15, 1.0 + 0.05 * math.log(n)))


def _parse_dt(iso_str: str) -> datetime:
    s = (iso_str or "").strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)


class _DisjointSet:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_duplicates(
    items: list[dict[str, Any]],
    embeddings: np.ndarray | None = None,
    window_hours: float = 48.0,
    emb_threshold: float = 0.94,
    tfidf_threshold: float = 0.72,
) -> list[dict[str, Any]]:
    """Cluster duplicate/repost news within a 48h span without transitive multi-week chaining."""
    n = len(items)
    if n == 0:
        return []

    parsed_dts = [_parse_dt(str(it.get("published_at", ""))) for it in items]
    order = sorted(range(n), key=lambda idx: parsed_dts[idx])

    lemma_docs: list[str] = []
    for idx in order:
        title = clean_text(str(items[idx].get("title", "")))
        text = clean_text(str(items[idx].get("text", "")))
        _, lemmas = tokenize_and_lemmatize(f"{title} {text[:1200]}")
        lemma_docs.append(" ".join(lemmas) if lemmas else title.lower())

    tfidf_mat = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000).fit_transform(lemma_docs)
    emb_ordered = embeddings[order] if embeddings is not None else None

    window_sec = float(window_hours) * 3600.0
    ts_ordered = [parsed_dts[idx].timestamp() for idx in order]

    # Greedy single-linkage anchored within 48h of cluster start to prevent multi-day chaining
    clusters: list[dict[str, Any]] = []  # {"rep_pos": int, "start_ts": float, "members_pos": list[int]}
    active_start = 0

    for pos in range(n):
        t_cur = ts_ordered[pos]
        while active_start < len(clusters) and (t_cur - clusters[active_start]["start_ts"]) > window_sec:
            active_start += 1

        matched_cluster: dict[str, Any] | None = None
        if active_start < len(clusters):
            cand_clusters = [c for c in clusters[active_start:] if (t_cur - c["start_ts"]) <= window_sec]
            if cand_clusters:
                rep_positions = [c["rep_pos"] for c in cand_clusters]
                tf_sims = (tfidf_mat[pos] @ tfidf_mat[rep_positions].T).toarray()[0]
                if emb_ordered is not None:
                    e_sims = emb_ordered[rep_positions] @ emb_ordered[pos]
                    is_match = (e_sims >= emb_threshold) | (tf_sims >= tfidf_threshold) | ((e_sims >= 0.90) & (tf_sims >= 0.30))
                    combined_score = np.where(is_match, np.maximum(e_sims, tf_sims), -1.0)
                else:
                    is_match = tf_sims >= tfidf_threshold
                    combined_score = np.where(is_match, tf_sims, -1.0)
                best_i = int(np.argmax(combined_score))
                if combined_score[best_i] > 0.0:
                    matched_cluster = cand_clusters[best_i]

        if matched_cluster is not None:
            matched_cluster["members_pos"].append(pos)
            # Promote longer text as representative
            orig_i = order[pos]
            rep_i = order[matched_cluster["rep_pos"]]
            len_cur = len(clean_text(str(items[orig_i].get("title", "")))) + len(clean_text(str(items[orig_i].get("text", ""))))
            len_rep = len(clean_text(str(items[rep_i].get("title", "")))) + len(clean_text(str(items[rep_i].get("text", ""))))
            if len_cur > len_rep:
                matched_cluster["rep_pos"] = pos
        else:
            clusters.append({"rep_pos": pos, "start_ts": t_cur, "members_pos": [pos]})

    enriched = [dict(it) for it in items]
    for c_info in clusters:
        members = [order[p] for p in c_info["members_pos"]]
        canonical_idx = max(
            members,
            key=lambda idx: (
                len(clean_text(str(items[idx].get("title", ""))))
                + len(clean_text(str(items[idx].get("text", "")))),
                -parsed_dts[idx].timestamp(),
            ),
        )
        canon = items[canonical_idx]
        canon_key = (
            str(canon.get("url_hash") or "")
            or str(canon.get("url") or "")
            or f"{canon.get('source','')}|{canon.get('published_at','')}|{canon.get('title','')}"
        )
        cluster_id = "cl_" + hashlib.sha256(canon_key.encode("utf-8")).hexdigest()[:16]

        unique_sources = {
            str(items[idx].get("source") or "unknown").strip().lower()
            for idx in members
        }
        sources_count = max(1, len(unique_sources))
        c_src = compute_c_src(sources_count)
        urls = [
            str(items[idx].get("url")).strip()
            for idx in members
            if items[idx].get("url")
        ]
        seen_urls: list[str] = []
        for u in urls:
            if u not in seen_urls:
                seen_urls.append(u)

        for idx in members:
            enriched[idx]["cluster_id"] = cluster_id
            enriched[idx]["is_canonical"] = 1 if idx == canonical_idx else 0
            enriched[idx]["canonical_index"] = canonical_idx
            enriched[idx]["sources_count"] = sources_count
            enriched[idx]["c_src"] = round(c_src, 4)
            enriched[idx]["source_urls"] = seen_urls
            enriched[idx]["title_normalized"] = normalize_pass_display(
                clean_text(str(enriched[idx].get("title", "")))
            )

    return enriched
