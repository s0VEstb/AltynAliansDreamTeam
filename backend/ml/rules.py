"""Deterministic polarity/emergency guardrails and autonomous corporate explanations."""

from __future__ import annotations

import re
from typing import Any

from backend.ontology import (
    CATEGORY_IDS,
    CATEGORY_MAP,
    DEPARTMENT_IDS,
    DEPARTMENT_MAP,
    sanitize_explanation,
)

_QUAKE_RE = re.compile(r"(землетрясен|подземн\w*\s+толч|магнитуд|сейсм)", flags=re.IGNORECASE)
_MAG_RE = re.compile(r"(?:магнитуд\w*|m)\s*[:=]?\s*(\d(?:[.,]\d)?)", flags=re.IGNORECASE)
_OUTAGE_RE = re.compile(
    r"(веерн\w*\s+отключен|ограничен\w*\s+(?:мощност|электроэнерг)|дефицит\w*\s+(?:мощност|электроэнерг)|энергодефицит|аварийн\w*\s+отключен)",
    flags=re.IGNORECASE,
)
_MUNICIPAL_BISHKEK_OUTAGE_RE = re.compile(r"(список улиц|в части бишкека|районах бишкека|планов\w*\s+(?:отключен|работ|ремонт)\w*.*бишкек)", flags=re.IGNORECASE)
_PASS_CLOSURE_RE = re.compile(r"(перекрыт|закрыт|лавин|снежн\w*\s+занос|ограничен\w*\s+движен)", flags=re.IGNORECASE)


def _zero_prediction(explanation: str) -> dict[str, Any]:
    return {
        "is_relevant": 0,
        "tone": "neutral",
        "categories": {c: 0.0 for c in CATEGORY_IDS},
        "impact": 0.0,
        "departments": [],
        "explanation": sanitize_explanation(explanation),
    }


def apply_guardrails(
    title: str,
    text: str,
    domain_feats: dict[str, float],
    raw_pred: dict[str, Any],
    dept_probs: dict[str, float],
) -> dict[str, Any]:
    """Enforce domain sign rules, homonym filters, emergency floors, and strict invariants."""
    blob = f"{title} {text}".lower()

    has_direct = bool(domain_feats.get("has_alliance_altyn") or domain_feats.get("has_jeruy"))
    has_mining = bool(domain_feats.get("has_gold_mining"))
    has_talas = bool(domain_feats.get("has_talas"))
    has_pass = bool(domain_feats.get("has_pass_otmok_teo"))
    has_energy = bool(domain_feats.get("has_energy_grid_dgu"))
    has_kg = bool(domain_feats.get("has_kyrgyzstan") or has_direct or has_talas or has_pass)

    # 1. Hard stop on sports/jewelry homonyms without mining or company mention
    if domain_feats.get("has_noise_homonym", 0.0) >= 1.0 and not (has_direct or has_mining):
        return _zero_prediction(
            "Событие не относится к деятельности ОсОО «Альянс Алтын» (спортивный или нецелевой омоним)."
        )

    if domain_feats.get("has_noise_topic", 0.0) >= 1.0 and not (has_direct or has_mining or has_energy):
        return _zero_prediction(
            "Новость относится к нецелевой тематике и не затрагивает производственные процессы компании."
        )

    is_relevant = int(raw_pred.get("is_relevant", 0))
    cats = {c: float(max(0.0, min(5.0, raw_pred.get("categories", {}).get(c, 0.0)))) for c in CATEGORY_IDS}
    impact = float(max(-5.0, min(5.0, raw_pred.get("impact", 0.0))))
    depts = [d for d in raw_pred.get("departments", []) if d in DEPARTMENT_MAP]

    # Trigger checks for critical or direct domain rules
    is_municipal_bishkek = bool(_MUNICIPAL_BISHKEK_OUTAGE_RE.search(blob)) and not (
        has_talas or has_direct or ("веерн" in blob) or ("дефицит" in blob)
    )
    if is_municipal_bishkek:
        return _zero_prediction(
            "Плановые локальные работы на городских сетях Бишкека не влияют на производственные объекты в Таласской области."
        )

    is_power_outage = bool(_OUTAGE_RE.search(blob)) and (has_talas or has_direct or has_kg)
    is_quake = bool(_QUAKE_RE.search(blob)) and (has_talas or has_direct or has_kg)
    mag_match = _MAG_RE.search(blob)
    quake_mag = float(mag_match.group(1).replace(",", ".")) if mag_match else 0.0
    is_critical_quake = is_quake and ((quake_mag >= 4.5 and (has_talas or has_direct or has_kg)) or has_talas or has_direct)
    is_pass_blocked = has_pass and bool(_PASS_CLOSURE_RE.search(blob))

    gold_dir = float(domain_feats.get("gold_dir", 0.0))
    usd_dir = float(domain_feats.get("usd_dir", 0.0))
    fuel_tariff_dir = float(domain_feats.get("fuel_tariff_dir", 0.0))

    has_clear_macro_trigger = (
        ("курс" in blob and "доллар" in blob and usd_dir != 0.0 and has_kg)
        or (fuel_tariff_dir > 0.0 and has_kg and any(w in blob for w in ("дизтоплив", "дизел", "гсм")))
    )

    if is_power_outage or is_critical_quake or is_pass_blocked or has_direct or has_clear_macro_trigger:
        is_relevant = 1

    if is_relevant == 0:
        return _zero_prediction(
            "Новость не оказывает прямого или отраслевого влияния на операционную деятельность ОсОО «Альянс Алтын»."
        )

    # 2. Emergency & polarity guardrails
    forced_depts: list[str] = []

    if is_power_outage:
        cats["technological"] = max(cats["technological"], 4.5)
        cats["economic"] = max(cats["economic"], 2.0)
        impact = min(impact if impact < 0 else -4.5, -4.2)
        forced_depts.extend(["energy_hpp", "zif", "mine", "procurement_logistics"])

    if is_critical_quake:
        cats["natural"] = max(cats["natural"], 4.5 if (quake_mag >= 4.5 or has_talas or has_direct) else 3.0)
        impact = min(impact if impact < 0 else -4.3, -4.2)
        forced_depts.extend(["geotech", "mine", "ohs", "executive"])

    if is_pass_blocked:
        cats["technological"] = max(cats["technological"], 4.0)
        cats["natural"] = max(cats["natural"], 3.0)
        severe = bool(re.search(r"(перекрыт|закрыт|лавин)", blob))
        impact = min(impact if impact < 0 else (-4.0 if severe else -3.0), -4.0 if severe else -3.0)
        forced_depts.extend(["procurement_logistics", "camp_admin"])

    if fuel_tariff_dir > 0 and has_kg and not is_power_outage and not is_quake:
        cats["economic"] = max(cats["economic"], 2.5)
        if domain_feats.get("has_law_tax_word"):
            cats["political"] = max(cats["political"], 2.0)
        if has_energy:
            cats["technological"] = max(cats["technological"], 2.5)
            forced_depts.append("energy_hpp")
        impact = min(impact if impact < 0 else -2.0, -1.5)
        forced_depts.extend(["procurement_logistics", "finance"])

    if usd_dir > 0 and has_kg and not (is_power_outage or is_quake or is_pass_blocked or fuel_tariff_dir > 0 or domain_feats.get("has_emergency_word")):
        cats["economic"] = max(cats["economic"], 2.0)
        impact = max(impact if impact > 0 else 1.8, 1.5)
        forced_depts.append("finance")

    if gold_dir > 0 and not (is_power_outage or is_quake or is_pass_blocked or domain_feats.get("has_law_tax_word") or domain_feats.get("has_emergency_word")):
        cats["economic"] = max(cats["economic"], 2.5)
        impact = max(impact if impact > 0 else 2.2, 1.5)
        forced_depts.append("finance")
    elif gold_dir < 0 and not (is_power_outage or is_quake or is_pass_blocked):
        cats["economic"] = max(cats["economic"], 2.5)
        impact = min(impact if impact < 0 else -2.0, -1.5)
        forced_depts.append("finance")

    # 3. Merge forced departments and fallback top-1 if empty
    for d in forced_depts:
        if d in DEPARTMENT_MAP and d not in depts:
            depts.append(d)

    if not depts:
        if dept_probs:
            best_dept = max(dept_probs.items(), key=lambda kv: kv[1])[0]
            if best_dept in DEPARTMENT_MAP:
                depts = [best_dept]
        if not depts:
            depts = ["executive"]

    # Keep list unique & capped at 6 departments sorted by forced priority / probability
    seen_depts: list[str] = []
    for d in depts:
        if d in DEPARTMENT_MAP and d not in seen_depts:
            seen_depts.append(d)
    if len(seen_depts) > 6:
        priority_set = set(forced_depts)
        kept = [d for d in seen_depts if d in priority_set]
        rest = sorted((d for d in seen_depts if d not in priority_set), key=lambda x: dept_probs.get(x, 0.0), reverse=True)
        seen_depts = (kept + rest)[:6]

    # 4. Mathematical consistency invariants
    max_cat = max(cats.values()) if cats else 0.0
    if max_cat < 1.0:
        best_cat = max(cats.items(), key=lambda kv: kv[1])[0]
        cats[best_cat] = 1.0
        max_cat = 1.0

    # Ensure non-zero impact for relevant events and enforce |impact| <= min(5.0, max_cat + 1.0)
    if abs(impact) < 0.25:
        impact = -1.0 if domain_feats.get("has_emergency_word") or domain_feats.get("has_law_tax_word") else 1.0
    cap = min(5.0, max_cat + 1.0)
    impact = float(max(-cap, min(cap, impact)))

    tone = "positive" if impact > 0 else ("negative" if impact < 0 else "neutral")

    rounded_cats = {k: round(float(v), 2) for k, v in cats.items()}
    rounded_impact = round(float(impact), 2)

    explanation = generate_local_explanation(
        is_relevant=1,
        tone=tone,
        impact=rounded_impact,
        categories=rounded_cats,
        departments=seen_depts,
        domain_feats=domain_feats,
    )

    return {
        "is_relevant": 1,
        "tone": tone,
        "categories": rounded_cats,
        "impact": rounded_impact,
        "departments": seen_depts,
        "explanation": explanation,
    }


def generate_local_explanation(
    is_relevant: int,
    tone: str,
    impact: float,
    categories: dict[str, float],
    departments: list[str],
    domain_feats: dict[str, float],
) -> str:
    """Build concise corporate explanation (1-2 sentences, zero '!' or emojis)."""
    if is_relevant == 0 or impact == 0.0:
        return sanitize_explanation(
            "Событие признано нерелевантным и не влияет на деятельность ОсОО «Альянс Алтын»."
        )

    top_cats = [
        str(CATEGORY_MAP[k]["name"]).lower()
        for k, v in sorted(categories.items(), key=lambda kv: kv[1], reverse=True)
        if v >= 1.0
    ][:2]
    cat_str = " и ".join(top_cats) if top_cats else "операционный"

    dept_names = [str(DEPARTMENT_MAP[d]["name"]).split("(")[0].strip() for d in departments[:3] if d in DEPARTMENT_MAP]
    dept_str = ", ".join(dept_names) if dept_names else "профильные службы"

    direction = "позитивное" if tone == "positive" else "негативное"
    context_notes: list[str] = []

    if domain_feats.get("has_energy_grid_dgu") and tone == "negative":
        context_notes.append(
            "при 100% текущей зависимости от внешней энергосети КР (ввод малой ГЭС в 2028 г.) риск требует перехода на ДГУ"
        )
    if domain_feats.get("has_pass_otmok_teo") and tone == "negative":
        context_notes.append(
            "осложняет снабжение рудника Джеруй и пересменку вахты 15/15 через перевал Өтмөк и перевал Тоо-Ашуу"
        )
    if domain_feats.get("usd_dir", 0.0) > 0 and tone == "positive":
        context_notes.append("рост курса USD укрепляет сомовую выручку экспортёра золота")
    if domain_feats.get("gold_dir", 0.0) > 0 and tone == "positive":
        context_notes.append("рост котировок золота напрямую повышает маржинальность реализации")
    elif domain_feats.get("gold_dir", 0.0) < 0 and tone == "negative":
        context_notes.append("снижение цены золота давит на выручку")

    first = f"Зафиксировано {direction} влияние ({impact:+.1f}) по контуру «{cat_str}»; затронуты службы: {dept_str}."
    if context_notes:
        second = f" Контекст: {'; '.join(context_notes)}."
    else:
        second = ""
    return sanitize_explanation(first + second)
