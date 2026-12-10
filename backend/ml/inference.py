"""Unified Contour 1 CPU inference engine (+ optional Contour 2 LLM wording)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from backend.config import MODEL_VERSION, get_settings
from backend.db import utc_now_iso
from backend.ml.features import (
    extract_feature_matrix,
    get_embedding_model,
    transform_hybrid_gbdt,
    transform_hybrid_linear,
)
from backend.ml.llm_enricher import enrich_explanation_llm
from backend.ml.preprocess import clean_text
from backend.ml.rules import apply_guardrails
from backend.ontology import CATEGORY_IDS, DEPARTMENT_IDS


def _proba_pos(est: Any, X: Any) -> np.ndarray:
    probs = est.predict_proba(X)
    if probs.ndim == 2 and probs.shape[1] >= 2:
        classes = list(est.classes_)
        pos_idx = classes.index(1) if 1 in classes else 1
        return np.asarray(probs[:, pos_idx], dtype=np.float32)
    only_cls = int(est.classes_[0]) if hasattr(est, "classes_") and len(est.classes_) else 0
    return np.full(X.shape[0], 1.0 if only_cls == 1 else 0.0, dtype=np.float32)


def _predict_clf_spec(spec: dict[str, Any], X_lin: Any, X_gbdt: np.ndarray) -> np.ndarray:
    kind = spec["kind"]
    model = spec["model"]
    if kind == "linear":
        return _proba_pos(model, X_lin)
    return _proba_pos(model, X_gbdt)


def _predict_reg_spec(spec: dict[str, Any], X_lin: Any, X_gbdt: np.ndarray) -> np.ndarray:
    kind = spec["kind"]
    model = spec["model"]
    if kind == "linear":
        return np.asarray(model.predict(X_lin), dtype=np.float32)
    return np.asarray(model.predict(X_gbdt), dtype=np.float32)


class Level1Scorer:
    """In-memory CPU scorer holding multilingual-e5-small and trained 4 ML heads."""

    def __init__(self, artifacts_dir: Path | None = None, offline_mode: bool | None = None) -> None:
        settings = get_settings()
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else settings.resolved_artifacts_dir
        self.offline_mode = settings.offline_mode if offline_mode is None else offline_mode
        model_path = self.artifacts_dir / "level1_models.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Trained Level 1 artifact not found: {model_path}")

        self.bundle: dict[str, Any] = joblib.load(model_path)
        self.emb_model = get_embedding_model(offline_mode=self.offline_mode)
        self.model_version = str(self.bundle.get("model_version", MODEL_VERSION))

    def score_batch(
        self,
        items: Sequence[dict[str, Any]],
        use_llm: bool = False,
        precomputed_embeddings: np.ndarray | None = None,
        apply_rules: bool = True,
    ) -> list[dict[str, Any]]:
        if not items:
            return []

        X_dense, domain_dicts, _ = extract_feature_matrix(
            items=items,
            artifacts_dir=self.artifacts_dir,
            model=self.emb_model,
            precomputed_embeddings=precomputed_embeddings,
        )

        full_preproc = self.bundle["full_preproc"]
        rel_preproc = self.bundle["rel_preproc"]
        X_full_lin = transform_hybrid_linear(items, X_dense, full_preproc)
        X_full_gbdt = transform_hybrid_gbdt(items, X_dense, full_preproc)
        X_rel_lin = transform_hybrid_linear(items, X_dense, rel_preproc)
        X_rel_gbdt = transform_hybrid_gbdt(items, X_dense, rel_preproc)

        rel_tau = float(self.bundle.get("relevance_threshold", 0.5))
        rel_probs = _predict_clf_spec(self.bundle["relevance_model"], X_full_lin, X_full_gbdt)
        rel_preds = (rel_probs >= rel_tau).astype(int)

        cat_models = self.bundle["category_models"]
        cats_mat = np.zeros((len(items), len(CATEGORY_IDS)), dtype=np.float32)
        for j, c in enumerate(CATEGORY_IDS):
            cats_mat[:, j] = np.clip(_predict_reg_spec(cat_models[c], X_rel_lin, X_rel_gbdt), 0.0, 5.0)

        X_imp_lin = hstack([X_rel_lin, csr_matrix(cats_mat * 0.25)], format="csr")
        X_imp_gbdt = np.hstack([X_rel_gbdt, cats_mat])
        sign_probs = _predict_clf_spec(self.bundle["impact_sign_model"], X_imp_lin, X_imp_gbdt)
        mags = np.clip(_predict_reg_spec(self.bundle["impact_mag_model"], X_imp_lin, X_imp_gbdt), 0.5, 5.0)
        raw_impacts = np.where(sign_probs >= 0.5, 1.0, -1.0) * mags

        dept_models = self.bundle["department_models"]
        dept_tau = float(self.bundle.get("department_threshold", 0.35))
        dept_prob_mat = np.zeros((len(items), len(DEPARTMENT_IDS)), dtype=np.float32)
        for j, d in enumerate(DEPARTMENT_IDS):
            dept_prob_mat[:, j] = _predict_clf_spec(dept_models[d], X_rel_lin, X_rel_gbdt)

        now = utc_now_iso()
        results: list[dict[str, Any]] = []
        for i, item in enumerate(items):
            title = clean_text(str(item.get("title", "")))
            text = clean_text(str(item.get("text") or title))
            source = str(item.get("source") or "manual")
            published_at = str(item.get("published_at") or now)

            dept_probs_map = {d: float(dept_prob_mat[i, j]) for j, d in enumerate(DEPARTMENT_IDS)}
            pred_depts = [d for d, p in sorted(dept_probs_map.items(), key=lambda kv: kv[1], reverse=True) if p >= dept_tau]

            raw_pred = {
                "is_relevant": int(rel_preds[i]),
                "categories": {c: float(cats_mat[i, j]) for j, c in enumerate(CATEGORY_IDS)},
                "impact": float(raw_impacts[i]),
                "departments": pred_depts,
            }
            if apply_rules:
                guarded = apply_guardrails(
                    title=title,
                    text=text,
                    domain_feats=domain_dicts[i],
                    raw_pred=raw_pred,
                    dept_probs=dept_probs_map,
                )
            else:
                rel_flag = int(raw_pred["is_relevant"])
                if rel_flag == 0:
                    guarded = {
                        "is_relevant": 0,
                        "tone": "neutral",
                        "categories": {c: 0.0 for c in CATEGORY_IDS},
                        "impact": 0.0,
                        "departments": [],
                        "explanation": "Нерелевантно.",
                    }
                else:
                    imp_v = float(max(-5.0, min(5.0, raw_pred["impact"])))
                    tone_v = "positive" if imp_v > 0 else ("negative" if imp_v < 0 else "neutral")
                    guarded = {
                        "is_relevant": 1,
                        "tone": tone_v,
                        "categories": {c: round(float(v), 2) for c, v in raw_pred["categories"].items()},
                        "impact": round(imp_v, 2),
                        "departments": pred_depts or [max(dept_probs_map.items(), key=lambda kv: kv[1])[0]],
                        "explanation": "Оценка чистого ML.",
                    }

            expl_llm: str | None = None
            if use_llm and guarded["is_relevant"] == 1:
                expl_llm = enrich_explanation_llm(title=title, text=text, local_score=guarded)

            cid = str(item.get("cluster_id") or "")
            if not cid:
                cid = "eval_" + hashlib.sha256(f"{source}|{published_at}|{title}".encode("utf-8")).hexdigest()[:12]

            results.append(
                {
                    "cluster_id": cid,
                    "canonical_news_id": int(item.get("id", 0)) if str(item.get("id", "")).isdigit() else 0,
                    "title": title,
                    "text_excerpt": text[:400],
                    "source": source,
                    "sources_count": int(item.get("sources_count", 1)),
                    "c_src": float(item.get("c_src", 1.0)),
                    "published_at": published_at,
                    "is_relevant": guarded["is_relevant"],
                    "relevance_prob": round(float(rel_probs[i]), 4),
                    "tone": guarded["tone"],
                    "categories": guarded["categories"],
                    "impact": guarded["impact"],
                    "departments": guarded["departments"],
                    "explanation": guarded["explanation"],
                    "explanation_local": guarded["explanation"],
                    "explanation_llm": expl_llm,
                    "model_version": self.model_version,
                    "scored_at": now,
                    "source_urls": item.get("source_urls") or ([item["url"]] if item.get("url") else []),
                }
            )
        return results

    def score_one(
        self,
        title: str,
        text: str,
        source: str = "manual",
        published_at: str | None = None,
        use_llm: bool = False,
    ) -> dict[str, Any]:
        return self.score_batch(
            [{"title": title, "text": text, "source": source, "published_at": published_at or utc_now_iso()}],
            use_llm=use_llm,
        )[0]
