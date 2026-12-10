"""Feature extraction (~427 dims): e5-small (384) + 23 ontology cosines + 20 domain features."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize

from backend.config import get_settings
from backend.ml.preprocess import clean_text, lemmatize_token, tokenize_and_lemmatize
from backend.ontology import (
    COMPANY_TERMS,
    DEPARTMENTS,
    DOWN_TERMS,
    EMERGENCY_TERMS,
    ENERGY_GRID_DGU_TERMS,
    FUEL_TARIFF_ENTITY_TERMS,
    GOLD_ENTITY_TERMS,
    GOLD_MINING_TERMS,
    HPP_PROJECT_TERMS,
    JERUY_TERMS,
    KYRGYZSTAN_TERMS,
    LAW_TAX_TERMS,
    NOISE_HOMONYM_TERMS,
    NOISE_TOPIC_TERMS,
    PASS_TERMS,
    RISK_CATEGORIES,
    SOCIAL_LABOR_TERMS,
    TALAS_TERMS,
    UP_TERMS,
    USD_ENTITY_TERMS,
)

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
_MODEL_CACHE: dict[bool, SentenceTransformer] = {}

DOMAIN_FEATURE_NAMES: tuple[str, ...] = (
    "has_alliance_altyn",
    "has_jeruy",
    "has_talas",
    "has_pass_otmok_teo",
    "has_kyrgyzstan",
    "has_gold_mining",
    "has_energy_grid_dgu",
    "has_hpp_project",
    "gold_dir",
    "usd_dir",
    "fuel_tariff_dir",
    "has_emergency_word",
    "has_law_tax_word",
    "has_social_labor_word",
    "has_noise_homonym",
    "has_noise_topic",
    "max_sim_dept",
    "max_sim_cat",
    "geo_multiplier",
    "text_len_log",
)

_UP_LEMMAS: tuple[str, ...] = UP_TERMS + (
    "вырасти",
    "расти",
    "подорожать",
    "укрепиться",
    "повысить",
    "повыситься",
    "увеличить",
    "увеличиться",
    "поднять",
    "подняться",
)
_DOWN_LEMMAS: tuple[str, ...] = DOWN_TERMS + (
    "упасть",
    "падать",
    "снизить",
    "снизиться",
    "подешеветь",
    "ослабнуть",
    "обвалиться",
    "сократить",
    "сократиться",
)
_NEGATION_TOKENS: frozenset[str] = frozenset({"не", "нет", "без", "not", "no", "never"})


def get_embedding_model(offline_mode: bool | None = None) -> SentenceTransformer:
    """Load and cache multilingual-e5-small on CPU, preferring local cache first."""
    if offline_mode is None:
        offline_mode = get_settings().offline_mode
    if offline_mode in _MODEL_CACHE:
        return _MODEL_CACHE[offline_mode]

    if offline_mode:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    try:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu", local_files_only=True)
    except Exception:
        if offline_mode:
            raise
        try:
            model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu", local_files_only=False)
        except TypeError:
            model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    _MODEL_CACHE[offline_mode] = model
    return model


def encode_passages(texts: Sequence[str], model: SentenceTransformer | None = None) -> np.ndarray:
    mdl = model or get_embedding_model()
    prefixed = [f"passage: {t}" for t in texts]
    arr = mdl.encode(
        prefixed,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(arr, dtype=np.float32)


def encode_queries(texts: Sequence[str], model: SentenceTransformer | None = None) -> np.ndarray:
    mdl = model or get_embedding_model()
    prefixed = [f"query: {t}" for t in texts]
    arr = mdl.encode(
        prefixed,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(arr, dtype=np.float32)


def build_or_load_prototypes(
    artifacts_dir: Path | None = None,
    model: SentenceTransformer | None = None,
    force_rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute or load L2-normalized E5 embeddings for 18 departments and 5 categories."""
    target_dir = artifacts_dir or get_settings().resolved_artifacts_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    proto_path = target_dir / "prototype_embeddings.npz"

    if proto_path.exists() and not force_rebuild:
        data = np.load(proto_path)
        return np.asarray(data["dept_emb"], dtype=np.float32), np.asarray(data["cat_emb"], dtype=np.float32)

    dept_texts = [f"{d['name']}. {d['description']}" for d in DEPARTMENTS]
    cat_texts = [f"{c['name']}. {c['description']}" for c in RISK_CATEGORIES]

    dept_emb = encode_queries(dept_texts, model=model)
    cat_emb = encode_queries(cat_texts, model=model)
    np.savez(proto_path, dept_emb=dept_emb, cat_emb=cat_emb)
    return dept_emb, cat_emb


def _contains_any(blob: str, terms: Sequence[str]) -> bool:
    return any(term in blob for term in terms)


def detect_factor_direction(
    raw_tokens: Sequence[str],
    lemmas: Sequence[str],
    entity_terms: Sequence[str],
    window: int = 8,
) -> float:
    """Detect directional movement (-1, 0, +1) within +/- window tokens of target entity."""
    n = len(raw_tokens)
    if n == 0:
        return 0.0

    up_score = 0
    down_score = 0
    for idx in range(n):
        tok_r = raw_tokens[idx]
        tok_l = lemmas[idx] if idx < len(lemmas) else lemmatize_token(tok_r)
        if not any(term in tok_r or term in tok_l for term in entity_terms):
            continue

        start = max(0, idx - window)
        end = min(n, idx + window + 1)
        for j in range(start, end):
            if j == idx:
                continue
            r_j = raw_tokens[j]
            l_j = lemmas[j] if j < len(lemmas) else lemmatize_token(r_j)
            negated = any(
                (k >= 0 and raw_tokens[k] in _NEGATION_TOKENS)
                for k in (j - 1, j - 2)
            )
            if any(u in r_j or u in l_j for u in _UP_LEMMAS):
                if negated:
                    down_score += 1
                else:
                    up_score += 1
            elif any(d in r_j or d in l_j for d in _DOWN_LEMMAS):
                if negated:
                    up_score += 1
                else:
                    down_score += 1

    if up_score > down_score:
        return 1.0
    if down_score > up_score:
        return -1.0
    return 0.0


def extract_domain_features(
    title: str,
    text: str,
    sim_depts: np.ndarray,
    sim_cats: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute the 20 deterministic domain features from title, text, and prototype cosines."""
    full_clean = clean_text(f"{title}. {text}")
    lower_blob = full_clean.lower()
    raw_tokens, lemmas = tokenize_and_lemmatize(full_clean)
    lemma_blob = " ".join(lemmas)
    combined_blob = f"{lower_blob} {lemma_blob}"

    has_alliance_altyn = float(_contains_any(lower_blob, COMPANY_TERMS))
    has_jeruy = float(_contains_any(lower_blob, JERUY_TERMS))
    has_talas = float(_contains_any(combined_blob, TALAS_TERMS))
    has_pass_otmok_teo = float(_contains_any(lower_blob, PASS_TERMS))
    has_kyrgyzstan = float(_contains_any(combined_blob, KYRGYZSTAN_TERMS))
    has_gold_mining = float(_contains_any(combined_blob, GOLD_MINING_TERMS))
    has_energy_grid_dgu = float(_contains_any(combined_blob, ENERGY_GRID_DGU_TERMS))
    has_hpp_project = float(_contains_any(lower_blob, HPP_PROJECT_TERMS))

    title_raw, title_lemmas = tokenize_and_lemmatize(clean_text(title))
    lead_raw, lead_lemmas = tokenize_and_lemmatize(clean_text(text)[:400])

    def _dir_priority(entity_terms: Sequence[str]) -> float:
        d_title = detect_factor_direction(title_raw, title_lemmas, entity_terms, window=8)
        if d_title != 0.0:
            return d_title
        return detect_factor_direction(lead_raw, lead_lemmas, entity_terms, window=8)

    gold_dir = _dir_priority(GOLD_ENTITY_TERMS)
    usd_dir = _dir_priority(USD_ENTITY_TERMS)
    fuel_tariff_dir = _dir_priority(FUEL_TARIFF_ENTITY_TERMS)

    has_emergency_word = float(_contains_any(combined_blob, EMERGENCY_TERMS))
    has_law_tax_word = float(_contains_any(combined_blob, LAW_TAX_TERMS))
    has_social_labor_word = float(_contains_any(combined_blob, SOCIAL_LABOR_TERMS))

    raw_homonym = _contains_any(combined_blob, NOISE_HOMONYM_TERMS)
    has_noise_homonym = float(
        raw_homonym and not (has_alliance_altyn or has_jeruy or has_gold_mining)
    )
    has_noise_topic = float(
        _contains_any(combined_blob, NOISE_TOPIC_TERMS)
        and not (has_alliance_altyn or has_jeruy or has_gold_mining or has_pass_otmok_teo)
    )

    max_sim_dept = float(np.max(sim_depts)) if len(sim_depts) else 0.0
    max_sim_cat = float(np.max(sim_cats)) if len(sim_cats) else 0.0

    if has_alliance_altyn or has_jeruy or has_talas or has_pass_otmok_teo:
        geo_multiplier = 1.3
    elif has_kyrgyzstan:
        geo_multiplier = 1.0
    else:
        geo_multiplier = 0.8

    text_len_log = float(math.log1p(len(full_clean)))

    values = [
        has_alliance_altyn,
        has_jeruy,
        has_talas,
        has_pass_otmok_teo,
        has_kyrgyzstan,
        has_gold_mining,
        has_energy_grid_dgu,
        has_hpp_project,
        gold_dir,
        usd_dir,
        fuel_tariff_dir,
        has_emergency_word,
        has_law_tax_word,
        has_social_labor_word,
        has_noise_homonym,
        has_noise_topic,
        max_sim_dept,
        max_sim_cat,
        geo_multiplier,
        text_len_log,
    ]
    feat_dict = dict(zip(DOMAIN_FEATURE_NAMES, values))
    return np.asarray(values, dtype=np.float32), feat_dict


def extract_feature_matrix(
    items: Sequence[dict[str, Any]],
    artifacts_dir: Path | None = None,
    model: SentenceTransformer | None = None,
    precomputed_embeddings: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict[str, float]], np.ndarray]:
    """Build (N, 427) feature matrix: 384 e5 + 18 dept cos + 5 cat cos + 20 domain features."""
    if not items:
        return np.zeros((0, 427), dtype=np.float32), [], np.zeros((0, 384), dtype=np.float32)

    mdl = model or get_embedding_model()
    dept_emb, cat_emb = build_or_load_prototypes(artifacts_dir=artifacts_dir, model=mdl)

    if precomputed_embeddings is not None:
        v_news = np.asarray(precomputed_embeddings, dtype=np.float32)
    else:
        passages = [
            f"{clean_text(str(it.get('title', '')))}. {clean_text(str(it.get('text', '')))[:1500]}"
            for it in items
        ]
        v_news = encode_passages(passages, model=mdl)
    sim_depts = v_news @ dept_emb.T
    sim_cats = v_news @ cat_emb.T

    domain_rows: list[np.ndarray] = []
    domain_dicts: list[dict[str, float]] = []
    for i, it in enumerate(items):
        vec, d_dict = extract_domain_features(
            title=str(it.get("title", "")),
            text=str(it.get("text", "")),
            sim_depts=sim_depts[i],
            sim_cats=sim_cats[i],
        )
        domain_rows.append(vec)
        domain_dicts.append(d_dict)

    domain_mat = np.vstack(domain_rows).astype(np.float32)
    X = np.hstack([v_news, sim_depts.astype(np.float32), sim_cats.astype(np.float32), domain_mat])
    return X, domain_dicts, v_news


def _prep_text_pair(items: Sequence[dict[str, Any]]) -> tuple[list[str], list[str]]:
    lemma_docs: list[str] = []
    raw_docs: list[str] = []
    for it in items:
        title = clean_text(str(it.get("title", "")))
        text = clean_text(str(it.get("text", "")))[:1500]
        raw_docs.append(f"{title} {text}".strip())
        _, lemmas = tokenize_and_lemmatize(f"{title} {text}")
        lemma_docs.append(" ".join(lemmas) if lemmas else title.lower())
    return lemma_docs, raw_docs


def fit_hybrid_preprocessor(items: Sequence[dict[str, Any]], X_dense: np.ndarray) -> dict[str, Any]:
    """Fit word/char TF-IDF, tabular scaler, PCA, and SVD strictly on training slice."""
    lemma_docs, raw_docs = _prep_text_pair(items)
    n = len(items)
    vec_word = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, min_df=1)
    X_w = vec_word.fit_transform(lemma_docs)

    vec_char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=25000,
        sublinear_tf=True,
        min_df=2 if n >= 20 else 1,
    )
    vec_char.fit(raw_docs)

    sc_tab = StandardScaler().fit(X_dense[:, 384:])

    n_pca = max(2, min(32, n - 1, 384))
    pca_emb = PCA(n_components=n_pca, random_state=42).fit(X_dense[:, :384])

    n_svd = max(2, min(32, n - 1, X_w.shape[1] - 1 if X_w.shape[1] > 2 else 2))
    svd_word = TruncatedSVD(n_components=n_svd, random_state=42).fit(X_w)

    return {
        "vec_word": vec_word,
        "vec_char": vec_char,
        "sc_tab": sc_tab,
        "pca_emb": pca_emb,
        "svd_word": svd_word,
    }


def transform_hybrid_linear(
    items: Sequence[dict[str, Any]],
    X_dense: np.ndarray,
    preproc: dict[str, Any],
) -> csr_matrix:
    """Build balanced sparse matrix: E5 (384) + norm tabular (43) + word TF-IDF + char TF-IDF."""
    lemma_docs, raw_docs = _prep_text_pair(items)
    v_emb = csr_matrix(X_dense[:, :384] * 3.0)
    tab_scaled = preproc["sc_tab"].transform(X_dense[:, 384:])
    tab_norm = csr_matrix(normalize(tab_scaled, norm="l2") * 1.5)
    X_w = preproc["vec_word"].transform(lemma_docs) * 2.0
    X_c = preproc["vec_char"].transform(raw_docs) * 2.0
    return hstack([v_emb, tab_norm, X_w, X_c], format="csr")


def transform_hybrid_gbdt(
    items: Sequence[dict[str, Any]],
    X_dense: np.ndarray,
    preproc: dict[str, Any],
) -> np.ndarray:
    """Build compact dense matrix for LightGBM: PCA(E5) + SVD(TF-IDF) + 43 domain/cosine features."""
    lemma_docs, _ = _prep_text_pair(items)
    X_w = preproc["vec_word"].transform(lemma_docs)
    emb_low = preproc["pca_emb"].transform(X_dense[:, :384])
    w_low = preproc["svd_word"].transform(X_w)
    return np.hstack([emb_low, w_low, X_dense[:, 384:]]).astype(np.float32)
