"""Offline autonomy tests: scoring & index must work cleanly without Gemini API or network."""

from __future__ import annotations

from datetime import datetime, timezone

from backend.index.engine import simulate_event_impact
from backend.ml.inference import Level1Scorer


def test_offline_autonomy_without_llm_key(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("ALTYN_OFFLINE_MODE", "true")
    monkeypatch.setenv("ALTYN_USE_LLM", "false")

    scorer = Level1Scorer(offline_mode=True)
    title = "В Таласской области введены веерные отключения электроэнергии"
    text = "Дефицит мощности в энергосистеме вынуждает переходить на резервные ДГУ."

    res_local = scorer.score_one(title, text, use_llm=False)
    res_llm_flag = scorer.score_one(title, text, use_llm=True)

    assert res_local["explanation_llm"] is None
    assert res_llm_flag["explanation_llm"] is None
    assert res_local["impact"] == res_llm_flag["impact"]
    assert res_local["departments"] == res_llm_flag["departments"]

    ref = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    s1 = simulate_event_impact(events=[], macro_rows=[], new_event=res_local, as_of_dt=ref)
    s2 = simulate_event_impact(events=[], macro_rows=[], new_event=res_llm_flag, as_of_dt=ref)
    assert abs(s1["index_after"] - s2["index_after"]) <= 0.5
