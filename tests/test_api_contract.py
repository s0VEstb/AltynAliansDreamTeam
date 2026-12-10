"""Integration tests for all 7 FastAPI REST endpoints and Pydantic contracts."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.config import get_settings


@pytest.fixture()
def client(tmp_path: Path):
    snap = get_settings().resolved_snapshot_path
    test_db = tmp_path / "test_api.db"
    if snap.exists():
        shutil.copy2(snap, test_db)
    with TestClient(app) as tc:
        app.state.db_path = test_db
        yield tc


def test_health_and_meta_endpoints(client: TestClient) -> None:
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "ok"
    assert health["macro_count"] >= 0

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    meta = r_meta.json()
    assert len(meta["departments"]) == 18
    assert len(meta["risk_categories"]) == 5


def test_index_and_events_endpoints(client: TestClient) -> None:
    r_idx = client.get("/api/index?days=30&offline=true")
    assert r_idx.status_code == 200
    idx = r_idx.json()
    assert -5.0 <= idx["current_index"] <= 5.0
    assert idx["status_badge"] in ("norma", "pending", "avariya")
    assert len(idx["categories"]) == 5
    assert len(idx["macro_indicators"]) == 4
    assert len(idx["history"]) == 30

    r_ev = client.get("/api/events?days=30&limit=10")
    assert r_ev.status_code == 200
    ev = r_ev.json()
    assert "total" in ev and "items" in ev


def test_evaluate_single_and_batch(client: TestClient) -> None:
    # 1. Sport gold homonym -> 0
    r_sport = client.post(
        "/api/evaluate",
        json={
            "title": "Сборная КР выиграла золото на чемпионате Азии по борьбе",
            "text": "Спортсмен завоевал золотую медаль на международном турнире в Бишкеке.",
            "source": "test",
            "simulate_index": True,
        },
    )
    assert r_sport.status_code == 200
    d_sport = r_sport.json()
    assert d_sport["event"]["is_relevant"] == 0
    assert d_sport["event"]["impact"] == 0.0
    assert d_sport["index_before"] is not None

    # 2. Power outage -> <= -4
    r_power = client.post(
        "/api/evaluate",
        json={
            "title": "В Таласской области введены веерные отключения электроэнергии",
            "text": "Из-за дефицита мощности вводятся графики ограничений электроснабжения.",
            "source": "test",
            "simulate_index": True,
        },
    )
    assert r_power.status_code == 200
    d_power = r_power.json()
    assert d_power["event"]["impact"] <= -4.0
    assert "energy_hpp" in d_power["event"]["departments"]

    # 3. Batch JSON
    r_batch = client.post(
        "/api/evaluate/batch",
        json=[
            {"title": "Курс доллара в Кыргызстане вырос на 2 процента", "text": "Укрепление доллара на рынке.", "source": "t1"},
            {"title": "Футбольный клуб провел тренировку", "text": "Команда готовится к матчу.", "source": "t2"},
        ],
    )
    assert r_batch.status_code == 200
    batch = r_batch.json()
    assert batch["summary"]["total"] == 2

    # 4. Batch CSV upload
    csv_bytes = "title,text,source\n\"Землетрясение в Таласе магнитудой 5.2\",\"Подземные толчки в Таласской области.\",usgs\n".encode("utf-8")
    r_csv = client.post(
        "/api/evaluate/batch",
        files={"file": ("batch.csv", csv_bytes, "text/csv")},
    )
    assert r_csv.status_code == 200
    csv_res = r_csv.json()
    assert csv_res["summary"]["total"] == 1
    assert csv_res["items"][0]["impact"] <= -4.0


def test_offline_refresh_endpoint(client: TestClient) -> None:
    r_ref = client.post("/api/refresh?offline=true")
    assert r_ref.status_code == 200
    data = r_ref.json()
    assert data["macro_updated"] == 0
    assert data["current_index"] is not None
