"""Training pipeline: 5-fold GroupKFold (Hybrid E5+TFIDF Linear vs LightGBM) for 4 ML heads."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import warnings
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error, recall_score
from sklearn.model_selection import GroupKFold

from backend.config import MODEL_VERSION, get_settings
from backend.ml.features import (
    build_or_load_prototypes,
    extract_feature_matrix,
    fit_hybrid_preprocessor,
    transform_hybrid_gbdt,
    transform_hybrid_linear,
)
from backend.ml.preprocess import clean_text, tokenize_and_lemmatize
from backend.ontology import CATEGORY_IDS, DEPARTMENT_IDS

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    HAS_LIGHTGBM = True
except Exception:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    HAS_LIGHTGBM = False

logger = logging.getLogger(__name__)


def _norm_title_key(title: str) -> str:
    return " ".join(clean_text(title).lower().split())


def load_labeled_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            cats_raw = item.get("categories") or {}
            cats = {
                c: float(cats_raw.get(c, item.get(f"cat_{c}", 0.0)))
                for c in CATEGORY_IDS
            }
            cid = str(item.get("cluster_id") or "").strip()
            if not cid:
                cid = "row_" + hashlib.sha256(_norm_title_key(str(item.get("title", idx))).encode("utf-8")).hexdigest()[:12]
            rows.append(
                {
                    "id": str(item.get("id", idx)),
                    "cluster_id": cid,
                    "title": str(item.get("title", "")),
                    "text": str(item.get("text") or item.get("title", "")),
                    "source": str(item.get("source", "dataset")),
                    "published_at": str(item.get("published_at", "")),
                    "is_relevant": int(item.get("is_relevant", 0)),
                    "tone": str(item.get("tone", "neutral")),
                    "categories": cats,
                    "impact": float(item.get("impact", 0.0)),
                    "departments": [d for d in (item.get("departments") or []) if d in DEPARTMENT_IDS],
                    "explanation": str(item.get("explanation", "")),
                }
            )
    return rows


def filter_out_golden(train_rows: list[dict[str, Any]], golden_path: Path | None) -> list[dict[str, Any]]:
    if golden_path is None or not golden_path.exists():
        return train_rows
    golden = load_labeled_jsonl(golden_path)
    blocked_cids = {r["cluster_id"] for r in golden}
    blocked_titles = {_norm_title_key(r["title"]) for r in golden}
    filtered = [
        r
        for r in train_rows
        if r["cluster_id"] not in blocked_cids and _norm_title_key(r["title"]) not in blocked_titles
    ]
    removed = len(train_rows) - len(filtered)
    if removed:
        logger.info("Excluded %d rows overlapping with golden_test", removed)
    return filtered


def _make_gbdt_clf(n_samples: int, class_weight: str | None = None) -> Any:
    if HAS_LIGHTGBM:
        return LGBMClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=max(3, min(15, max(3, n_samples // 15))),
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight=class_weight,
            n_jobs=1,
            random_state=42,
            verbosity=-1,
        )
    return HistGradientBoostingClassifier(max_depth=4, max_iter=100, random_state=42)


def _make_gbdt_reg(n_samples: int) -> Any:
    if HAS_LIGHTGBM:
        return LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=max(3, min(15, max(3, n_samples // 15))),
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=1,
            random_state=42,
            verbosity=-1,
        )
    return HistGradientBoostingRegressor(max_depth=4, max_iter=100, random_state=42)


def _safe_proba_pos(est: Any, X: Any) -> np.ndarray:
    probs = est.predict_proba(X)
    if probs.ndim == 2 and probs.shape[1] >= 2:
        classes = list(est.classes_)
        pos_idx = classes.index(1) if 1 in classes else 1
        return np.asarray(probs[:, pos_idx], dtype=np.float32)
    only_cls = int(est.classes_[0]) if hasattr(est, "classes_") and len(est.classes_) else 0
    return np.full(X.shape[0], 1.0 if only_cls == 1 else 0.0, dtype=np.float32)


def _select_relevance_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float, float]:
    """Select tau maximizing F1 under FPR < 0.05 (with recall >= 0.80), else FPR <= 0.10."""
    candidates = np.linspace(0.30, 0.85, 56)
    neg_count = max(1, int(np.sum(y_true == 0)))

    best_strict = None
    best_soft = None
    best_any = None

    for tau in candidates:
        pred = (y_prob >= tau).astype(int)
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fpr = fp / neg_count
        f1 = float(f1_score(y_true, pred, zero_division=0))
        rec = float(recall_score(y_true, pred, zero_division=0))

        if fpr < 0.05 and rec >= 0.80:
            if best_strict is None or f1 > best_strict[1]:
                best_strict = (float(tau), f1, fpr)
        if fpr <= 0.10:
            if best_soft is None or f1 > best_soft[1]:
                best_soft = (float(tau), f1, fpr)
        if best_any is None or f1 > best_any[1]:
            best_any = (float(tau), f1, fpr)

    return best_strict or best_soft or best_any or (0.5, 0.0, 1.0)


def _prepare_fold_cache(
    rows: Sequence[dict[str, Any]],
    X_dense: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> list[dict[str, Any]]:
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        return []
    gkf = GroupKFold(n_splits=n_splits)
    cache: list[dict[str, Any]] = []
    for tr_idx, va_idx in gkf.split(X_dense, y, groups):
        tr_rows = [rows[i] for i in tr_idx]
        va_rows = [rows[i] for i in va_idx]
        preproc = fit_hybrid_preprocessor(tr_rows, X_dense[tr_idx])
        cache.append(
            {
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "X_tr_lin": transform_hybrid_linear(tr_rows, X_dense[tr_idx], preproc),
                "X_va_lin": transform_hybrid_linear(va_rows, X_dense[va_idx], preproc),
                "X_tr_gbdt": transform_hybrid_gbdt(tr_rows, X_dense[tr_idx], preproc),
                "X_va_gbdt": transform_hybrid_gbdt(va_rows, X_dense[va_idx], preproc),
            }
        )
    return cache


def _cv_oof_binary_cached(
    fold_cache: list[dict[str, Any]],
    y: np.ndarray,
    kind: str,
    c_val: float = 1.5,
    class_weight: str | None = None,
    extra_feats: np.ndarray | None = None,
) -> np.ndarray:
    n = len(y)
    oof = np.zeros(n, dtype=np.float32)
    if not fold_cache or len(np.unique(y)) < 2:
        return oof

    for f in fold_cache:
        tr, va = f["tr_idx"], f["va_idx"]
        y_tr = y[tr]
        if kind == "linear":
            X_tr = hstack([f["X_tr_lin"], csr_matrix(extra_feats[tr] * 0.25)], format="csr") if extra_feats is not None else f["X_tr_lin"]
            X_va = hstack([f["X_va_lin"], csr_matrix(extra_feats[va] * 0.25)], format="csr") if extra_feats is not None else f["X_va_lin"]
            if len(np.unique(y_tr)) < 2:
                clf = DummyClassifier(strategy="constant", constant=int(y_tr[0])).fit(X_tr, y_tr)
            else:
                clf = LogisticRegression(C=c_val, max_iter=1000, class_weight=class_weight, random_state=42).fit(X_tr, y_tr)
        else:
            X_tr = np.hstack([f["X_tr_gbdt"], extra_feats[tr]]) if extra_feats is not None else f["X_tr_gbdt"]
            X_va = np.hstack([f["X_va_gbdt"], extra_feats[va]]) if extra_feats is not None else f["X_va_gbdt"]
            if len(np.unique(y_tr)) < 2:
                clf = DummyClassifier(strategy="constant", constant=int(y_tr[0])).fit(X_tr, y_tr)
            else:
                clf = _make_gbdt_clf(len(tr), class_weight=class_weight).fit(X_tr, y_tr)
        oof[va] = _safe_proba_pos(clf, X_va)
    return oof


def _cv_oof_reg_cached(
    fold_cache: list[dict[str, Any]],
    y: np.ndarray,
    kind: str,
    alpha: float = 8.0,
    extra_feats: np.ndarray | None = None,
) -> np.ndarray:
    n = len(y)
    oof = np.zeros(n, dtype=np.float32)
    if not fold_cache:
        return oof

    for f in fold_cache:
        tr, va = f["tr_idx"], f["va_idx"]
        if kind == "linear":
            X_tr = hstack([f["X_tr_lin"], csr_matrix(extra_feats[tr] * 0.25)], format="csr") if extra_feats is not None else f["X_tr_lin"]
            X_va = hstack([f["X_va_lin"], csr_matrix(extra_feats[va] * 0.25)], format="csr") if extra_feats is not None else f["X_va_lin"]
            reg = Ridge(alpha=alpha, random_state=42).fit(X_tr, y[tr])
        else:
            X_tr = np.hstack([f["X_tr_gbdt"], extra_feats[tr]]) if extra_feats is not None else f["X_tr_gbdt"]
            X_va = np.hstack([f["X_va_gbdt"], extra_feats[va]]) if extra_feats is not None else f["X_va_gbdt"]
            reg = _make_gbdt_reg(len(tr)).fit(X_tr, y[tr])
        oof[va] = np.asarray(reg.predict(X_va), dtype=np.float32)
    return oof


def _lemma_string(item: dict[str, Any]) -> str:
    _, lemmas = tokenize_and_lemmatize(f"{item.get('title', '')} {item.get('text', '')[:1200]}")
    return " ".join(lemmas)


def train_tfidf_baseline(rows: list[dict[str, Any]]) -> dict[str, Any]:
    docs = [_lemma_string(r) for r in rows]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, min_df=1)
    X_tfidf = vec.fit_transform(docs)

    y_rel = np.array([r["is_relevant"] for r in rows], dtype=int)
    rel_clf = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
    if len(np.unique(y_rel)) >= 2:
        rel_clf.fit(X_tfidf, y_rel)
    else:
        rel_clf = DummyClassifier(strategy="constant", constant=int(y_rel[0])).fit(X_tfidf, y_rel)

    rel_idx = [i for i, r in enumerate(rows) if r["is_relevant"] == 1]
    X_rel = X_tfidf[rel_idx]
    cat_regs: dict[str, Any] = {}
    for c in CATEGORY_IDS:
        yc = np.array([rows[i]["categories"][c] for i in rel_idx], dtype=np.float32)
        cat_regs[c] = Ridge(alpha=2.0, random_state=42).fit(X_rel, yc)

    y_imp = np.array([rows[i]["impact"] for i in rel_idx], dtype=np.float32)
    imp_reg = Ridge(alpha=2.0, random_state=42).fit(X_rel, y_imp)

    dept_clfs: dict[str, Any] = {}
    for d in DEPARTMENT_IDS:
        yd = np.array([1 if d in rows[i]["departments"] else 0 for i in rel_idx], dtype=int)
        if np.sum(yd) >= 2 and len(np.unique(yd)) >= 2:
            dept_clfs[d] = LogisticRegression(C=2.0, max_iter=1000, random_state=42).fit(X_rel, yd)
        else:
            dept_clfs[d] = DummyClassifier(strategy="constant", constant=int(yd[0]) if len(yd) else 0).fit(X_rel, yd)

    return {
        "vectorizer": vec,
        "relevance_clf": rel_clf,
        "category_regs": cat_regs,
        "impact_reg": imp_reg,
        "department_clfs": dept_clfs,
    }


def train_all(
    train_path: Path,
    golden_path: Path | None = None,
    artifacts_dir: Path | None = None,
    model_version: str = MODEL_VERSION,
    extra_train_paths: list[Path] | None = None,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore", category=UserWarning)
    settings = get_settings()
    target_artifacts = artifacts_dir or settings.resolved_artifacts_dir
    target_artifacts.mkdir(parents=True, exist_ok=True)

    raw_rows = load_labeled_jsonl(train_path)
    seen_cids = {r["cluster_id"] for r in raw_rows}
    seen_titles = {_norm_title_key(r["title"]) for r in raw_rows}
    for ep in extra_train_paths or []:
        if ep and ep.exists():
            for r in load_labeled_jsonl(ep):
                if r["cluster_id"] not in seen_cids and _norm_title_key(r["title"]) not in seen_titles:
                    raw_rows.append(r)
                    seen_cids.add(r["cluster_id"])
                    seen_titles.add(_norm_title_key(r["title"]))
    rows = filter_out_golden(raw_rows, golden_path)
    if len(rows) < 20:
        raise ValueError(f"Too few training rows after filtering: {len(rows)}")

    build_or_load_prototypes(artifacts_dir=target_artifacts, force_rebuild=True)
    X_dense, _, _ = extract_feature_matrix(rows, artifacts_dir=target_artifacts)

    groups = np.array([r["cluster_id"] for r in rows])
    y_rel = np.array([r["is_relevant"] for r in rows], dtype=int)

    full_cache = _prepare_fold_cache(rows, X_dense, y_rel, groups)
    full_preproc = fit_hybrid_preprocessor(rows, X_dense)
    X_full_lin = transform_hybrid_linear(rows, X_dense, full_preproc)
    X_full_gbdt = transform_hybrid_gbdt(rows, X_dense, full_preproc)

    # Head 1: Relevance (Hybrid L2-Linear C tuning vs LightGBM)
    best_lin = (-1.0, 1.0, 0.5, 1.5)  # f1, fpr, tau, C
    for c_cand in (0.5, 1.5, 4.0):
        oof_c = _cv_oof_binary_cached(full_cache, y_rel, kind="linear", c_val=c_cand)
        tau_c, f1_c, fpr_c = _select_relevance_threshold(y_rel, oof_c)
        if f1_c > best_lin[0]:
            best_lin = (f1_c, fpr_c, tau_c, c_cand)

    oof_rel_gbm = _cv_oof_binary_cached(full_cache, y_rel, kind="gbdt")
    tau_gbm, f1_gbm, fpr_gbm = _select_relevance_threshold(y_rel, oof_rel_gbm)

    if (f1_gbm > best_lin[0] + 0.005) and (fpr_gbm <= best_lin[1] + 0.02):
        rel_winner = "lightgbm" if HAS_LIGHTGBM else "hgb"
        rel_tau = tau_gbm
        rel_spec = {"kind": "gbdt", "model": _make_gbdt_clf(len(rows)).fit(X_full_gbdt, y_rel)}
        rel_cv = {"f1": round(f1_gbm, 4), "fpr": round(fpr_gbm, 4), "tau": round(rel_tau, 4)}
    else:
        rel_winner = f"hybrid_linear(C={best_lin[3]})"
        rel_tau = best_lin[2]
        rel_spec = {"kind": "linear", "model": LogisticRegression(C=best_lin[3], max_iter=1000, random_state=42).fit(X_full_lin, y_rel)}
        rel_cv = {"f1": round(best_lin[0], 4), "fpr": round(best_lin[1], 4), "tau": round(rel_tau, 4)}

    # Relevant subset for Heads 2-4
    rel_mask = y_rel == 1
    rows_rel = [r for r, m in zip(rows, rel_mask) if m]
    X_rel_dense = X_dense[rel_mask]
    groups_rel = groups[rel_mask]
    y_dummy_rel = np.ones(len(rows_rel), dtype=int)

    rel_cache = _prepare_fold_cache(rows_rel, X_rel_dense, y_dummy_rel, groups_rel)
    rel_preproc = fit_hybrid_preprocessor(rows_rel, X_rel_dense)
    X_rel_lin = transform_hybrid_linear(rows_rel, X_rel_dense, rel_preproc)
    X_rel_gbdt = transform_hybrid_gbdt(rows_rel, X_rel_dense, rel_preproc)

    # Head 2: 5 Category Regressors
    cat_models: dict[str, dict[str, Any]] = {}
    cat_winners: dict[str, str] = {}
    cat_cv_mae: dict[str, float] = {}
    oof_cats = np.zeros((len(rows_rel), len(CATEGORY_IDS)), dtype=np.float32)

    for j, c in enumerate(CATEGORY_IDS):
        yc = np.array([r["categories"][c] for r in rows_rel], dtype=np.float32)
        best_alpha = 8.0
        mae_lin = 999.0
        oof_c_lin = np.zeros(len(rows_rel), dtype=np.float32)
        for alpha_cand in (2.0, 8.0, 20.0):
            oof_cand = np.clip(_cv_oof_reg_cached(rel_cache, yc, kind="linear", alpha=alpha_cand), 0.0, 5.0)
            mae_cand = float(mean_absolute_error(yc, oof_cand))
            if mae_cand < mae_lin:
                mae_lin, best_alpha, oof_c_lin = mae_cand, alpha_cand, oof_cand

        oof_c_gbm = np.clip(_cv_oof_reg_cached(rel_cache, yc, kind="gbdt"), 0.0, 5.0)
        mae_gbm = float(mean_absolute_error(yc, oof_c_gbm))

        if mae_gbm + 0.01 < mae_lin:
            cat_winners[c] = "lightgbm" if HAS_LIGHTGBM else "hgb"
            cat_models[c] = {"kind": "gbdt", "model": _make_gbdt_reg(len(rows_rel)).fit(X_rel_gbdt, yc)}
            oof_cats[:, j] = oof_c_gbm
            cat_cv_mae[c] = round(mae_gbm, 4)
        else:
            cat_winners[c] = f"hybrid_linear(a={best_alpha})"
            cat_models[c] = {"kind": "linear", "model": Ridge(alpha=best_alpha, random_state=42).fit(X_rel_lin, yc)}
            oof_cats[:, j] = oof_c_lin
            cat_cv_mae[c] = round(mae_lin, 4)

    # Head 3: Impact Sign + Magnitude
    y_imp = np.array([r["impact"] for r in rows_rel], dtype=np.float32)
    y_sign = (y_imp >= 0).astype(int)
    y_mag = np.abs(y_imp)

    X_imp_lin = hstack([X_rel_lin, csr_matrix(oof_cats * 0.25)], format="csr")
    X_imp_gbdt = np.hstack([X_rel_gbdt, oof_cats])

    oof_sign_lin = _cv_oof_binary_cached(rel_cache, y_sign, kind="linear", c_val=1.5, extra_feats=oof_cats)
    oof_sign_gbm = _cv_oof_binary_cached(rel_cache, y_sign, kind="gbdt", extra_feats=oof_cats)
    sign_f1_lin = float(f1_score(y_sign, (oof_sign_lin >= 0.5).astype(int), average="macro", zero_division=0))
    sign_f1_gbm = float(f1_score(y_sign, (oof_sign_gbm >= 0.5).astype(int), average="macro", zero_division=0))
    if sign_f1_gbm > sign_f1_lin + 0.005:
        sign_winner = "lightgbm" if HAS_LIGHTGBM else "hgb"
        sign_spec = {"kind": "gbdt", "model": _make_gbdt_clf(len(rows_rel)).fit(X_imp_gbdt, y_sign)}
        oof_sign_prob = oof_sign_gbm
    else:
        sign_winner = "hybrid_linear"
        sign_spec = {"kind": "linear", "model": LogisticRegression(C=1.5, max_iter=1000, random_state=42).fit(X_imp_lin, y_sign)}
        oof_sign_prob = oof_sign_lin

    oof_mag_lin = np.clip(_cv_oof_reg_cached(rel_cache, y_mag, kind="linear", alpha=8.0, extra_feats=oof_cats), 0.5, 5.0)
    oof_mag_gbm = np.clip(_cv_oof_reg_cached(rel_cache, y_mag, kind="gbdt", extra_feats=oof_cats), 0.5, 5.0)
    mag_mae_lin = float(mean_absolute_error(y_mag, oof_mag_lin))
    mag_mae_gbm = float(mean_absolute_error(y_mag, oof_mag_gbm))
    if mag_mae_gbm + 0.01 < mag_mae_lin:
        mag_winner = "lightgbm" if HAS_LIGHTGBM else "hgb"
        mag_spec = {"kind": "gbdt", "model": _make_gbdt_reg(len(rows_rel)).fit(X_imp_gbdt, y_mag)}
        oof_mag = oof_mag_gbm
    else:
        mag_winner = "hybrid_linear"
        mag_spec = {"kind": "linear", "model": Ridge(alpha=8.0, random_state=42).fit(X_imp_lin, y_mag)}
        oof_mag = oof_mag_lin

    oof_imp_pred = np.where(oof_sign_prob >= 0.5, 1.0, -1.0) * oof_mag
    imp_mae_cv = float(mean_absolute_error(y_imp, oof_imp_pred))
    sp_corr = spearmanr(y_imp, oof_imp_pred).statistic
    imp_spearman_cv = 0.0 if np.isnan(sp_corr) else float(sp_corr)

    # Head 4: 18 Departments OneVsRest (unbalanced log-loss probabilities + threshold tuning)
    dept_models: dict[str, dict[str, Any]] = {}
    dept_winners: dict[str, str] = {}
    oof_dept_probs = np.zeros((len(rows_rel), len(DEPARTMENT_IDS)), dtype=np.float32)
    y_dept_mat = np.zeros((len(rows_rel), len(DEPARTMENT_IDS)), dtype=int)

    for j, d in enumerate(DEPARTMENT_IDS):
        yd = np.array([1 if d in r["departments"] else 0 for r in rows_rel], dtype=int)
        y_dept_mat[:, j] = yd
        if int(np.sum(yd)) < 2 or len(np.unique(yd)) < 2:
            dept_winners[d] = "dummy"
            dept_models[d] = {"kind": "dummy", "model": DummyClassifier(strategy="constant", constant=0).fit(X_rel_gbdt, yd)}
            continue

        oof_d_lin = _cv_oof_binary_cached(rel_cache, yd, kind="linear", c_val=2.0, class_weight=None)
        oof_d_gbm = _cv_oof_binary_cached(rel_cache, yd, kind="gbdt", class_weight=None)
        f1_d_lin = float(f1_score(yd, (oof_d_lin >= 0.35).astype(int), zero_division=0))
        f1_d_gbm = float(f1_score(yd, (oof_d_gbm >= 0.35).astype(int), zero_division=0))

        if f1_d_gbm > f1_d_lin + 0.01:
            dept_winners[d] = "lightgbm" if HAS_LIGHTGBM else "hgb"
            dept_models[d] = {"kind": "gbdt", "model": _make_gbdt_clf(len(rows_rel), class_weight=None).fit(X_rel_gbdt, yd)}
            oof_dept_probs[:, j] = oof_d_gbm
        else:
            dept_winners[d] = "hybrid_linear"
            dept_models[d] = {"kind": "linear", "model": LogisticRegression(C=2.0, max_iter=1000, random_state=42).fit(X_rel_lin, yd)}
            oof_dept_probs[:, j] = oof_d_lin

    best_dept_tau = 0.35
    best_dept_micro = -1.0
    for tau in np.linspace(0.20, 0.60, 17):
        pred_mat = (oof_dept_probs >= tau).astype(int)
        micro = float(f1_score(y_dept_mat, pred_mat, average="micro", zero_division=0))
        if micro > best_dept_micro:
            best_dept_micro = micro
            best_dept_tau = float(tau)

    bundle = {
        "model_version": model_version,
        "feature_mode": "hybrid_e5_tfidf_v1",
        "train_rows": len(rows),
        "relevant_rows": len(rows_rel),
        "full_preproc": full_preproc,
        "rel_preproc": rel_preproc,
        "relevance_model": rel_spec,
        "relevance_threshold": float(rel_tau),
        "category_models": cat_models,
        "impact_sign_model": sign_spec,
        "impact_mag_model": mag_spec,
        "department_models": dept_models,
        "department_threshold": float(best_dept_tau),
        "cv_summary": {
            "relevance": {"winner": rel_winner, **rel_cv},
            "categories": {"winners": cat_winners, "cv_mae": cat_cv_mae},
            "impact": {
                "sign_winner": sign_winner,
                "mag_winner": mag_winner,
                "sign_macro_f1": round(max(sign_f1_lin, sign_f1_gbm), 4),
                "cv_mae": round(imp_mae_cv, 4),
                "cv_spearman": round(imp_spearman_cv, 4),
            },
            "departments": {
                "tau": round(best_dept_tau, 4),
                "cv_micro_f1": round(best_dept_micro, 4),
                "winners": dept_winners,
            },
        },
    }

    joblib.dump(bundle, target_artifacts / "level1_models.joblib")
    tfidf_bundle = train_tfidf_baseline(rows)
    joblib.dump(tfidf_bundle, target_artifacts / "tfidf_baseline.joblib")

    return {
        "artifacts_dir": str(target_artifacts),
        "model_version": model_version,
        "train_rows": len(rows),
        "relevant_rows": len(rows_rel),
        "cv_summary": bundle["cv_summary"],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train Level 1 hybrid models and TF-IDF baseline.")
    parser.add_argument("--train", type=Path, default=settings.resolved_processed_dir / "train_labeled.jsonl")
    parser.add_argument("--extra-train", type=Path, nargs="*", default=[], help="Additional labeled JSONL files (e.g. prompt_dev.jsonl).")
    parser.add_argument("--exclude-golden", type=Path, default=settings.resolved_manual_dir / "golden_test.jsonl")
    parser.add_argument("--artifacts-dir", type=Path, default=settings.resolved_artifacts_dir)
    parser.add_argument("--model-version", type=str, default=MODEL_VERSION)
    args = parser.parse_args()

    res = train_all(
        train_path=args.train,
        golden_path=args.exclude_golden,
        artifacts_dir=args.artifacts_dir,
        model_version=args.model_version,
        extra_train_paths=args.extra_train,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
