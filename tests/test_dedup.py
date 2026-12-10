"""Stress tests for 48h repost deduplication and C_src credibility multiplier."""

from __future__ import annotations

import numpy as np

from backend.ml.preprocess import cluster_duplicates


def test_five_reposts_collapse_into_one_cluster() -> None:
    base_title = "На перевале Отмок из-за снегопада временно ограничено движение грузовиков"
    items = [
        {
            "id": i + 1,
            "url": f"https://media{i}.kg/news/10{i}",
            "title": base_title,
            "text": "Минтранс сообщает о расчистке дороги на перевале Отмок в Таласском направлении." + (" Подробнее в сводке." * i),
            "source": f"media{i}.kg",
            "published_at": f"2026-12-08T0{i}:15:00Z",
        }
        for i in range(5)
    ]
    # Add 1 unrelated news item
    items.append(
        {
            "id": 99,
            "url": "https://other.kg/news/99",
            "title": "Национальный банк утвердил график аукционов нот",
            "text": "Регулятор разместил краткосрочные ноты на внутреннем рынке.",
            "source": "other.kg",
            "published_at": "2026-12-08T10:00:00Z",
        }
    )
    # Add same repost 72h later -> outside 48h window -> separate cluster
    items.append(
        {
            "id": 100,
            "url": "https://late.kg/news/100",
            "title": base_title,
            "text": "Минтранс сообщает о расчистке дороги на перевале Отмок в Таласском направлении.",
            "source": "late.kg",
            "published_at": "2026-12-11T12:00:00Z",
        }
    )

    emb = np.zeros((len(items), 8), dtype=np.float32)
    emb[:5, 0] = 1.0
    emb[5, 1] = 1.0
    emb[6, 0] = 1.0

    clustered = cluster_duplicates(items, embeddings=emb, window_hours=48.0)

    first_five_cids = {clustered[i]["cluster_id"] for i in range(5)}
    assert len(first_five_cids) == 1
    assert clustered[4]["is_canonical"] == 1  # Longest text
    assert sum(clustered[i]["is_canonical"] for i in range(5)) == 1
    assert clustered[0]["sources_count"] == 5
    assert 1.0 < clustered[0]["c_src"] <= 1.15
    assert len(clustered[0]["source_urls"]) == 5

    # Unrelated and >48h items are in separate clusters
    assert clustered[5]["cluster_id"] != clustered[0]["cluster_id"]
    assert clustered[6]["cluster_id"] != clustered[0]["cluster_id"]
    assert clustered[5]["sources_count"] == 1
    assert clustered[5]["c_src"] == 1.0
