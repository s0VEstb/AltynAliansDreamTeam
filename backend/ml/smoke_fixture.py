"""Isolated smoke dataset builder (data/smoke/) using real news + rare-class examples."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from backend.config import ROOT_DIR
from backend.ml.preprocess import clean_text
from backend.ontology import (
    CATEGORY_IDS,
    COMPANY_TERMS,
    DEPARTMENT_IDS,
    ENERGY_GRID_DGU_TERMS,
    GOLD_MINING_TERMS,
    JERUY_TERMS,
    LAW_TAX_TERMS,
    NOISE_HOMONYM_TERMS,
    NOISE_TOPIC_TERMS,
    PASS_TERMS,
    SOCIAL_LABOR_TERMS,
    TALAS_TERMS,
    sanitize_explanation,
)


def _draft_label_real_news(row: dict[str, Any]) -> dict[str, Any]:
    """Deterministic draft labeler strictly for smoke pipeline verification (not final labeling)."""
    title = clean_text(str(row.get("title", "")))
    text = clean_text(str(row.get("text") or title))
    blob = f"{title} {text}".lower()

    has_direct = any(t in blob for t in COMPANY_TERMS + JERUY_TERMS)
    has_pass = any(t in blob for t in PASS_TERMS)
    has_talas = any(t in blob for t in TALAS_TERMS)
    has_mining = any(t in blob for t in GOLD_MINING_TERMS)
    has_energy = any(t in blob for t in ENERGY_GRID_DGU_TERMS)
    has_quake = any(w in blob for w in ("землетрясен", "подземн", "магнитуд", "сейсм"))
    has_law = any(t in blob for t in LAW_TAX_TERMS)
    has_social = any(t in blob for t in SOCIAL_LABOR_TERMS)
    has_homonym = any(t in blob for t in NOISE_HOMONYM_TERMS) and not (has_direct or has_mining)
    has_topic = any(t in blob for t in NOISE_TOPIC_TERMS) and not (has_direct or has_mining or has_energy)
    has_econ = any(w in blob for w in ("золото", "gold", "доллар", "usd", "сом", "нбкр", "нефт", "brent", "дизтоплив", "налог"))

    cats = {c: 0.0 for c in CATEGORY_IDS}
    depts: list[str] = []

    if has_homonym or has_topic or not (has_direct or has_pass or has_talas or has_mining or has_energy or has_quake or has_law or has_econ):
        return {
            "id": str(row.get("id", "")),
            "cluster_id": "sm_" + hashlib.sha256(title.encode("utf-8")).hexdigest()[:12],
            "title": title,
            "text": text,
            "source": str(row.get("source", "smoke")),
            "published_at": str(row.get("published_at", "2026-12-01T10:00:00Z")),
            "is_relevant": 0,
            "tone": "neutral",
            "categories": cats,
            "impact": 0.0,
            "departments": [],
            "explanation": sanitize_explanation("Нерелевантная для ОсОО «Альянс Алтын» новость."),
        }

    impact = 0.0
    if has_energy and any(w in blob for w in ("отключен", "дефицит", "лимит", "эконом", "веерн")):
        cats["technological"] = 4.0 if has_talas else 3.0
        cats["economic"] = 2.0
        impact = -4.2 if has_talas else -2.8
        depts.extend(["energy_hpp", "zif", "mine", "procurement_logistics"])
    elif has_pass and any(w in blob for w in ("снег", "перекрыт", "закрыт", "лавин", "гололед")):
        cats["technological"] = 3.5
        cats["natural"] = 3.5
        impact = -3.5 if any(w in blob for w in ("перекрыт", "закрыт", "лавин")) else -2.2
        depts.extend(["procurement_logistics", "camp_admin"])
    elif has_quake:
        cats["natural"] = 4.0 if ("талас" in blob or "5." in blob or "4." in blob) else 2.0
        impact = -4.0 if ("талас" in blob and ("5." in blob or "4." in blob)) else -1.5
        depts.extend(["geotech", "ohs", "mine"])
    elif has_law:
        cats["political"] = 3.0
        cats["economic"] = 2.0
        impact = -2.2 if any(w in blob for w in ("штраф", "повыш", "огранич", "запрет", "пошлин")) else 1.2
        depts.extend(["gr_pr", "finance", "executive"])
    elif has_direct:
        if any(w in blob for w in ("больниц", "экологи", "бюджет", "соглашен", "поддерж")):
            cats["social"] = 3.0
            cats["economic"] = 2.0
            impact = 2.2
            depts.extend(["gr_pr", "ecology", "executive"])
        else:
            cats["economic"] = 3.0
            impact = 1.8
            depts.extend(["executive", "mine"])
    elif has_econ:
        cats["economic"] = 2.5
        up = any(w in blob for w in ("вырос", "рост", "rally", "surge", "дорожа", "рекорд", "плюс"))
        down = any(w in blob for w in ("упал", "паден", "сниз", "drop", "fell", "fall"))
        if any(w in blob for w in ("дизтоплив", "гсм", "бензин", "нефт", "тариф")):
            impact = -2.0 if up else 1.5
            depts.extend(["procurement_logistics", "finance"])
        elif any(w in blob for w in ("золот", "gold", "доллар", "usd")):
            impact = 2.0 if up else (-2.0 if down else 0.8)
            depts.append("finance")
        else:
            impact = 1.0 if up else -1.0
            depts.append("finance")
    elif has_social:
        cats["social"] = 2.5
        impact = -1.5 if any(w in blob for w in ("митинг", "протест", "забастов")) else 1.0
        depts.extend(["gr_pr", "hr"])
    else:
        cats["economic"] = 1.5
        impact = 1.0
        depts.append("executive")

    if not depts:
        depts = ["executive"]
    tone = "positive" if impact > 0 else ("negative" if impact < 0 else "neutral")
    return {
        "id": str(row.get("id", "")),
        "cluster_id": "sm_" + hashlib.sha256(title.encode("utf-8")).hexdigest()[:12],
        "title": title,
        "text": text,
        "source": str(row.get("source", "smoke")),
        "published_at": str(row.get("published_at", "2026-12-01T10:00:00Z")),
        "is_relevant": 1,
        "tone": tone,
        "categories": cats,
        "impact": round(impact, 2),
        "departments": list(dict.fromkeys(depts)),
        "explanation": sanitize_explanation(f"Smoke-разметка: оценка влияния {impact:+.1f}."),
    }


def _synthetic_coverage_examples() -> list[dict[str, Any]]:
    """Guaranteed diverse examples covering all 18 departments, all 5 categories, and critical edge cases."""
    specs = [
        # mine & zif
        ("Расширение вскрышных работ на карьере Джеруй увеличило добычу руды", "На руднике Джеруй запущена новая смена горной техники для отработки верхних уступов карьера.", 1, {"economic": 2, "political": 0, "social": 0, "technological": 3, "natural": 0}, 2.5, ["mine", "zif"]),
        ("Плановый ремонт шаровой мельницы на ЗИФ Джеруй сократил время простоя", "Золотоизвлекательная фабрика перешла на модернизированные футеровки мельниц без потерь извлечения.", 1, {"economic": 2, "political": 0, "social": 0, "technological": 3, "natural": 0}, 2.2, ["zif", "assets_maint"]),
        # energy_hpp
        ("В Таласской области введены веерные отключения электроэнергии", "Из-за дефицита мощности в энергосистеме Кыргызстана рудник и ЗИФ переводятся на резервные ДГУ при 0% собственной генерации до 2028 года.", 1, {"economic": 3, "political": 0, "social": 1, "technological": 5, "natural": 1}, -4.6, ["energy_hpp", "zif", "mine", "procurement_logistics"]),
        ("Строительство малой ГЭС Альянс Гидро идёт по графику к 2028 году", "Завершён этап проектирования водозабора будущей малой ГЭС мощностью до 24 МВт в Таласской области.", 1, {"economic": 2, "political": 1, "social": 1, "technological": 3, "natural": 0}, 2.4, ["energy_hpp", "capex", "executive"]),
        # assets_maint
        ("Задержки поставок запчастей для самосвалов на руднике", "Увеличились сроки обслуживания гидравлических узлов карьерных самосвалов в ремонтной зоне.", 1, {"economic": 2, "political": 0, "social": 0, "technological": 3, "natural": 0}, -2.4, ["assets_maint", "procurement_logistics", "mine"]),
        ("Внедрена предиктивная диагностика подшипников дробильного комплекса", "Служба технического состояния активов запустила вибромониторинг ключевого оборудования.", 1, {"economic": 1, "political": 0, "social": 0, "technological": 3, "natural": 0}, 2.0, ["assets_maint", "data_analytics"]),
        # geotech
        ("Обильные дожди вызвали оползневые процессы на склонах в Таласском районе", "Усилен геотехнический мониторинг устойчивости бортов карьера и хвостохранилища.", 1, {"economic": 1, "political": 0, "social": 0, "technological": 2, "natural": 4}, -3.5, ["geotech", "mine", "ohs"]),
        ("Уточнена геомеханическая модель бортов карьера Джеруй", "Геотехническая служба подтвердила стабильность коэффициента запаса устойчивости откосов.", 1, {"economic": 0, "political": 0, "social": 0, "technological": 2, "natural": 2}, 1.8, ["geotech", "mine"]),
        # capex
        ("Начата реконструкция технологической дороги на участке Джеруй", "Управление капитального строительства ввело дополнительную спецтехнику для укрепления дорожного полотна.", 1, {"economic": 2, "political": 0, "social": 0, "technological": 3, "natural": 0}, 2.0, ["capex", "procurement_logistics"]),
        ("Удорожание строительных металлоконструкций в регионе", "Рост цен на арматуру и цемент увеличивает смету инфраструктурных объектов.", 1, {"economic": 3, "political": 0, "social": 0, "technological": 2, "natural": 0}, -2.3, ["capex", "finance", "procurement_logistics"]),
        # procurement_logistics
        ("Движение грузовиков через перевал Өтмөк временно перекрыто из-за лавин", "Минтранс КР закрыл проезд по перевалу Өтмөк на сутки для расчистки снежных заносов.", 1, {"economic": 2, "political": 0, "social": 1, "technological": 4, "natural": 4}, -4.0, ["procurement_logistics", "camp_admin"]),
        ("Стоимость дизельного топлива на АЗС Кыргызстана выросла на 6 процентов", "Нефтетрейдеры сообщили о росте оптовых цен на ГСМ и дизтопливо для горных предприятий.", 1, {"economic": 4, "political": 0, "social": 0, "technological": 2, "natural": 0}, -3.0, ["procurement_logistics", "finance", "energy_hpp"]),
        # finance
        ("Мировая цена золота обновила исторический максимум выше 3800 долларов", "Котировки золота растут на фоне глобального спроса, поддерживая экспортную выручку.", 1, {"economic": 4, "political": 0, "social": 0, "technological": 0, "natural": 0}, 3.5, ["finance", "executive"]),
        ("Курс доллара в Кыргызстане плавно вырос на 2 процента", "Национальная валюта ослабла к доллару США на валютном рынке Бишкека.", 1, {"economic": 3, "political": 0, "social": 0, "technological": 0, "natural": 0}, 1.8, ["finance"]),
        # hr
        ("Дефицит горных инженеров и операторов спецтехники в Кыргызстане", "Рынок труда испытывает нехватку квалифицированных кадров для работы вахтой 15/15.", 1, {"economic": 1, "political": 0, "social": 3, "technological": 1, "natural": 0}, -2.2, ["hr", "mine"]),
        ("Запущена программа стажировок для выпускников технических вузов Таласа", "Компания усиливает локальный найм и обучение специалистов вахтовых смен.", 1, {"economic": 1, "political": 0, "social": 3, "technological": 0, "natural": 0}, 2.0, ["hr", "gr_pr"]),
        # ohs
        ("Госинспекция усилила проверки промышленной безопасности на горных объектах", "Регулятор требует внеплановый аудит средств индивидуальной защиты и буровзрывных работ.", 1, {"economic": 1, "political": 2, "social": 1, "technological": 2, "natural": 0}, -1.8, ["ohs", "mine"]),
        ("На объектах Альянс Алтын зафиксировано 365 дней без травматизма", "Служба охраны труда и промбезопасности провела комплексное обучение персонала.", 1, {"economic": 0, "political": 0, "social": 2, "technological": 1, "natural": 0}, 2.5, ["ohs", "hr"]),
        # ecology
        ("Независимый отбор проб воды в реке близ Джеруя не выявил превышений ПДК", "Экологический мониторинг подтвердил соответствие нормам воздуха и водных ресурсов.", 1, {"economic": 0, "political": 1, "social": 2, "technological": 1, "natural": 1}, 2.4, ["ecology", "gr_pr"]),
        ("Ужесточены требования к рекультивации и экологической отчётности недропользователей", "Минприроды вводит новые стандарты контроля выбросов и обращения с отходами.", 1, {"economic": 2, "political": 3, "social": 1, "technological": 1, "natural": 0}, -2.2, ["ecology", "gr_pr"]),
        # gr_pr
        ("В Жогорку Кенеше предложен новый налог на роялти при добыче золота", "Депутаты рассматривают повышение налоговой нагрузки на горнорудные компании КР.", 1, {"economic": 4, "political": 4, "social": 1, "technological": 0, "natural": 0}, -3.6, ["gr_pr", "finance", "executive"]),
        ("Жители Таласской области и компания согласовали социальный пакет на год", "Проведены общественные слушания по программам развития местной инфраструктуры.", 1, {"economic": 1, "political": 1, "social": 4, "technological": 0, "natural": 0}, 2.5, ["gr_pr"]),
        # security
        ("На объектах рудника усилен пропускной режим и охрана периметра", "Служба безопасности пресекла попытку несанкционированного проезда на технологическую территорию.", 1, {"economic": 1, "political": 0, "social": 1, "technological": 1, "natural": 0}, -1.5, ["security", "ohs"]),
        ("Служба безопасности внедрила систему видеонаблюдения с контролем КПП", "Модернизирована защита складских помещений и готовой продукции от хищений.", 1, {"economic": 0, "political": 0, "social": 0, "technological": 2, "natural": 0}, 1.8, ["security", "it_asu"]),
        # it_asu
        ("Участились фишинговые кибератаки на промышленные предприятия Центральной Азии", "Специалисты ИТ и АСУ ТП усиливают защиту корпоративных серверов и каналов связи.", 1, {"economic": 1, "political": 0, "social": 0, "technological": 4, "natural": 0}, -2.8, ["it_asu", "security"]),
        ("Завершена автоматизация диспетчеризации транспорта на ЗИФ и карьере", "Управление по ИТ и АСУ развернуло стабильную радиосеть передачи данных.", 1, {"economic": 1, "political": 0, "social": 0, "technological": 3, "natural": 0}, 2.2, ["it_asu", "data_analytics"]),
        # data_analytics
        ("Отдел дата-аналитики запустил модель мониторинга рисков внешней среды", "Система прогнозного анализа объединяет новости Кыргызстана, макропоказатели и погоду.", 1, {"economic": 1, "political": 0, "social": 0, "technological": 3, "natural": 0}, 2.5, ["data_analytics", "executive"]),
        ("Внедрена методология контроля извлечения золота по данным АСУ ТП", "Аналитики выявили резервы оптимизации расхода реагентов на ЗИФ.", 1, {"economic": 2, "political": 0, "social": 0, "technological": 2, "natural": 0}, 2.0, ["data_analytics", "zif"]),
        # medical
        ("Сезонный подъём заболеваемости ОРВИ в Таласской области потребовал усиления медосмотров", "Медицинская служба организовала усиленный предсменный фильтр и вакцинацию вахтовых сотрудников.", 1, {"economic": 1, "political": 0, "social": 2, "technological": 0, "natural": 3}, -2.0, ["medical", "hr", "camp_admin"]),
        ("Медицинский пункт на вахте укомплектован новым диагностическим комплексом", "Медицинская служба расширила возможности первой помощи на высокогорном руднике.", 1, {"economic": 0, "political": 0, "social": 2, "technological": 1, "natural": 0}, 1.8, ["medical", "ohs"]),
        # camp_admin
        ("Снегопад на перевале Тоо-Ашуу затруднил перевозку вахтовой смены 15/15", "Доставка сотрудников между Бишкеком и Таласом задерживается на несколько часов.", 1, {"economic": 1, "political": 0, "social": 1, "technological": 3, "natural": 3}, -2.8, ["camp_admin", "hr", "procurement_logistics"]),
        ("В вахтовом посёлке обновлены системы отопления и горячего водоснабжения", "Административно-хозяйственная часть подготовила жилой корпус к зимнему периоду.", 1, {"economic": 0, "political": 0, "social": 2, "technological": 2, "natural": 0}, 1.8, ["camp_admin", "hr"]),
        # executive
        ("Стратегический совет акционеров утвердил инвестпрограмму ОсОО «Альянс Алтын»", "Руководство компании подтвердило планы модернизации производства и экологических проектов.", 1, {"economic": 3, "political": 1, "social": 1, "technological": 2, "natural": 0}, 3.0, ["executive", "finance", "capex"]),
        ("В Таласской области зафиксировано землетрясение магнитудой 5.2", "Подземные толчки ощущались в горных районах близ рудника; проводится внеочередной осмотр объектов.", 1, {"economic": 1, "political": 0, "social": 1, "technological": 3, "natural": 5}, -4.6, ["geotech", "mine", "ohs", "executive"]),
        # homonym / pure noise
        ("Сборная КР выиграла золото на чемпионате Азии по борьбе", "Борец вольного стиля завоевал золотую медаль на международном турнире.", 0, {"economic": 0, "political": 0, "social": 0, "technological": 0, "natural": 0}, 0.0, []),
        ("Ювелиры Бишкека представили новую коллекцию золотых колец", "На выставке в столице показали изделия из драгоценных металлов и браслеты.", 0, {"economic": 0, "political": 0, "social": 0, "technological": 0, "natural": 0}, 0.0, []),
        ("В центре Бишкека открылся новый ресторан национальной кухни", "Заведение рассчитано на 120 гостей и предлагает авторское меню.", 0, {"economic": 0, "political": 0, "social": 0, "technological": 0, "natural": 0}, 0.0, []),
        ("Футбольный клуб Дордой провёл товарищеский матч на сборах", "Команда готовится к новому сезону национального чемпионата по футболу.", 0, {"economic": 0, "political": 0, "social": 0, "technological": 0, "natural": 0}, 0.0, []),
    ]

    # Build 2 paraphrased variants per spec -> 1 set for train_smoke, 1 disjoint set for golden_smoke (only for selected)
    out: list[dict[str, Any]] = []
    for idx, (title, text, rel, cats, imp, depts) in enumerate(specs):
        tone = "positive" if imp > 0 else ("negative" if imp < 0 else "neutral")
        base_cid = f"syn_smoke_{idx:03d}"
        out.append(
            {
                "id": f"syn_{idx:03d}_a",
                "cluster_id": base_cid + "_a",
                "title": title,
                "text": text,
                "source": "smoke_synth",
                "published_at": "2026-12-05T09:00:00Z",
                "is_relevant": rel,
                "tone": tone,
                "categories": {c: float(cats[c]) for c in CATEGORY_IDS},
                "impact": float(imp),
                "departments": depts,
                "explanation": sanitize_explanation(f"Контрольный синтетический кейс с оценкой {imp:+.1f}."),
                "_split_hint": "train",
            }
        )
        # Paraphrased sibling in separate cluster for train/golden cross-coverage of rare departments
        out.append(
            {
                "id": f"syn_{idx:03d}_b",
                "cluster_id": base_cid + "_b",
                "title": f"{title} (мониторинг отрасли)",
                "text": f"Оперативное сообщение: {text}",
                "source": "smoke_synth",
                "published_at": "2026-12-06T09:00:00Z",
                "is_relevant": rel,
                "tone": tone,
                "categories": {c: float(cats[c]) for c in CATEGORY_IDS},
                "impact": float(imp),
                "departments": depts,
                "explanation": sanitize_explanation(f"Контрольный синтетический кейс (дубль-парафраз) {imp:+.1f}."),
                "_split_hint": "golden" if idx % 2 == 0 else "train",
            }
        )
    return out


def build_smoke_datasets(output_dir: Path | None = None, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    target_dir = output_dir or (ROOT_DIR / "data" / "smoke")
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_jsonl = ROOT_DIR / "data 2" / "raw_news.jsonl"
    real_rows: list[dict[str, Any]] = []
    if raw_jsonl.exists():
        with raw_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    real_rows.append(json.loads(line))

    selected_real: list[dict[str, Any]] = []
    if real_rows:
        labeled_real = [_draft_label_real_news(r) for r in real_rows]
        rel_items = [r for r in labeled_real if r["is_relevant"] == 1]
        noise_items = [r for r in labeled_real if r["is_relevant"] == 0]
        rng.shuffle(rel_items)
        rng.shuffle(noise_items)
        # Deduplicate by cluster_id
        seen_cids: set[str] = set()
        for item in rel_items[:75] + noise_items[:35]:
            if item["cluster_id"] in seen_cids:
                continue
            seen_cids.add(item["cluster_id"])
            selected_real.append(item)

    synth_rows = _synthetic_coverage_examples()
    train_rows: list[dict[str, Any]] = []
    golden_rows: list[dict[str, Any]] = []

    for r in synth_rows:
        hint = r.pop("_split_hint")
        if hint == "golden":
            golden_rows.append(r)
        else:
            train_rows.append(r)

    for idx, r in enumerate(selected_real):
        if idx % 5 == 0 and len(golden_rows) < 40:
            golden_rows.append(r)
        else:
            train_rows.append(r)

    train_path = target_dir / "train_smoke.jsonl"
    golden_path = target_dir / "golden_smoke.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for row in train_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with golden_path.open("w", encoding="utf-8") as fh:
        for row in golden_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    dept_counts = {d: sum(1 for r in train_rows if d in r["departments"]) for d in DEPARTMENT_IDS}
    return {
        "train_path": str(train_path),
        "golden_path": str(golden_path),
        "train_count": len(train_rows),
        "golden_count": len(golden_rows),
        "real_used": len(selected_real),
        "dept_min_count": min(dept_counts.values()),
        "dept_counts": dept_counts,
    }


def main() -> None:
    res = build_smoke_datasets()
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
