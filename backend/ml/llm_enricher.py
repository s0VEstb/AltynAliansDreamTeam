"""Optional Contour 2 LLM explanation polisher with strict timeout and silent fallback."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from backend.config import get_settings
from backend.ontology import sanitize_explanation

logger = logging.getLogger(__name__)


def enrich_explanation_llm(
    title: str,
    text: str,
    local_score: dict[str, Any],
    api_key: str | None = None,
    timeout_sec: float = 6.0,
) -> str | None:
    """Optionally polish wording via Gemini without altering any numeric scores."""
    settings = get_settings()
    if settings.offline_mode:
        return None
    key = (api_key or settings.gemini_api_key or "").strip()
    if not key:
        return None

    def _call() -> str | None:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)
        prompt = (
            "Сформулируй деловое пояснение в 1-2 коротких предложениях для руководства "
            "золотодобывающей компании «Альянс Алтын» (месторождение Джеруй, Таласская область; "
            "малая ГЭС вводится в 2028 году, сейчас 100% зависимость от внешней сети КР и ДГУ). "
            "Строго без восклицательных знаков и без эмодзи. Не меняй числовые оценки.\n"
            f"Новость: {title}. {text[:600]}\n"
            f"Оценка: влияние={local_score.get('impact')}, тон={local_score.get('tone')}, "
            f"службы={','.join(local_score.get('departments', []))}.\n"
            f"Базовое пояснение: {local_score.get('explanation', '')}"
        )
        cfg = types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=180,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=cfg,
        )
        raw = getattr(resp, "text", None)
        if not raw:
            return None
        return sanitize_explanation(str(raw))

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_call)
        try:
            return fut.result(timeout=timeout_sec)
        except FuturesTimeoutError:
            logger.warning("Contour 2 LLM enrichment timed out after %.1fs; using Contour 1 text", timeout_sec)
            return None
        except Exception as exc:
            logger.warning("Contour 2 LLM enrichment skipped (%s); using Contour 1 text", type(exc).__name__)
            return None
