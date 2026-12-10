"""Unit tests for ontology rules, polarity guardrails, and explanation hygiene."""

from __future__ import annotations

import numpy as np

from backend.config import get_settings
from backend.ml.features import extract_domain_features
from backend.ml.inference import Level1Scorer
from backend.ml.rules import apply_guardrails
from backend.ontology import CATEGORY_IDS, DEPARTMENT_IDS


def _empty_raw_pred() -> dict:
    return {
        "is_relevant": 0,
        "categories": {c: 0.0 for c in CATEGORY_IDS},
        "impact": 0.0,
        "departments": [],
    }


def _run_guardrails(title: str, text: str, raw_pred: dict | None = None) -> dict:
    _, domain = extract_domain_features(
        title=title,
        text=text,
        sim_depts=np.zeros(len(DEPARTMENT_IDS), dtype=np.float32),
        sim_cats=np.zeros(len(CATEGORY_IDS), dtype=np.float32),
    )
    dept_probs = {d: 0.1 for d in DEPARTMENT_IDS}
    return apply_guardrails(
        title=title,
        text=text,
        domain_feats=domain,
        raw_pred=raw_pred or _empty_raw_pred(),
        dept_probs=dept_probs,
    )


def _assert_hygiene(res: dict) -> None:
    expl = res["explanation"]
    assert "!" not in expl
    assert "Пионерский" not in expl
    assert "2700" not in expl
    for d in res["departments"]:
        assert d in DEPARTMENT_IDS


def test_sport_gold_homonym_is_noise() -> None:
    res = _run_guardrails(
        "Сборная КР выиграла золото на чемпионате Азии по борьбе",
        "Спортсмен завоевал золотую медаль на международном турнире в Бишкеке.",
        raw_pred={
            "is_relevant": 1,
            "categories": {c: 3.0 for c in CATEGORY_IDS},
            "impact": 3.0,
            "departments": ["finance"],
        },
    )
    assert res["is_relevant"] == 0
    assert res["impact"] == 0.0
    assert res["tone"] == "neutral"
    assert all(v == 0.0 for v in res["categories"].values())
    assert res["departments"] == []
    _assert_hygiene(res)


def test_usd_growth_is_positive() -> None:
    res = _run_guardrails(
        "Курс доллара в Кыргызстане вырос на 2 процента",
        "Официальный курс доллара США к сому укрепился на фоне внешнего спроса.",
    )
    assert res["is_relevant"] == 1
    assert res["impact"] > 0.0
    assert res["tone"] == "positive"
    assert "finance" in res["departments"]
    _assert_hygiene(res)


def test_diesel_price_growth_is_negative() -> None:
    res = _run_guardrails(
        "Стоимость дизтоплива в Кыргызстане выросла на 8 процентов",
        "Оптовые цены на дизельное топливо и ГСМ повысились для промышленных потребителей.",
    )
    assert res["is_relevant"] == 1
    assert res["impact"] < 0.0
    assert res["tone"] == "negative"
    assert "procurement_logistics" in res["departments"]
    _assert_hygiene(res)


def test_talas_power_outage_is_critical_with_required_depts() -> None:
    res = _run_guardrails(
        "В Таласской области введены веерные отключения электроэнергии",
        "Из-за дефицита мощности в энергосистеме вводятся графики ограничений электроснабжения.",
    )
    assert res["is_relevant"] == 1
    assert res["impact"] <= -4.0
    assert res["tone"] == "negative"
    for req in ("energy_hpp", "zif", "mine", "procurement_logistics"):
        assert req in res["departments"]
    _assert_hygiene(res)


def test_talas_earthquake_is_critical_with_geotech() -> None:
    res = _run_guardrails(
        "В Таласской области зафиксировано землетрясение магнитудой 5.2",
        "Сейсмостанция зарегистрировала подземные толчки вблизи горных районов Таласской области.",
    )
    assert res["is_relevant"] == 1
    assert res["impact"] <= -4.0
    assert res["tone"] == "negative"
    assert "geotech" in res["departments"]
    _assert_hygiene(res)


def test_pass_display_normalization_in_explanation() -> None:
    res = _run_guardrails(
        "Снегопад перекрыл перевал Отмок и осложнил проезд через Тёо-Ашуу",
        "Дорожные службы расчищают снежные заносы на перевалах Отмок и Тёо-Ашуу.",
    )
    assert res["is_relevant"] == 1
    assert res["impact"] <= -3.0
    assert "Өтмөк" in res["explanation"]
    assert "Отмок" not in res["explanation"]
    _assert_hygiene(res)


def test_trained_scorer_if_present() -> None:
    art = get_settings().resolved_artifacts_dir / "level1_models.joblib"
    if not art.exists():
        return
    scorer = Level1Scorer()
    r1 = scorer.score_one(
        "Сборная КР выиграла золото на чемпионате Азии по борьбе",
        "Спортсмен завоевал золотую медаль на международном турнире в Бишкеке.",
    )
    assert r1["is_relevant"] == 0 and r1["impact"] == 0.0
    r2 = scorer.score_one(
        "В Таласской области введены веерные отключения электроэнергии",
        "Из-за дефицита мощности вводятся графики ограничений электроснабжения.",
    )
    assert r2["is_relevant"] == 1 and r2["impact"] <= -4.0
