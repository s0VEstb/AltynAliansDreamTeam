"""Independent evaluation of Contour 1 and TF-IDF baseline on held-out golden_test.jsonl."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)

from backend.config import get_settings
from backend.ml.inference import Level1Scorer
from backend.ml.preprocess import tokenize_and_lemmatize
from backend.ml.train import load_labeled_jsonl
from backend.ontology import CATEGORY_IDS, DEPARTMENT_IDS


def _score_tfidf_baseline(tfidf_bundle: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    vec = tfidf_bundle["vectorizer"]
    docs = [
        " ".join(tokenize_and_lemmatize(f"{r['title']} {r['text'][:1200]}")[1])
        for r in rows
    ]
    X = vec.transform(docs)
    rel_clf = tfidf_bundle["relevance_clf"]
    rel_pred = rel_clf.predict(X)
    clf_probs = rel_clf.predict_proba(X) if hasattr(rel_clf, "predict_proba") else np.empty((len(rows), 0))

    cats_pred = {
        c: np.clip(tfidf_bundle["category_regs"][c].predict(X), 0.0, 5.0)
        for c in CATEGORY_IDS
    }
    imp_pred = np.clip(tfidf_bundle["impact_reg"].predict(X), -5.0, 5.0)
    dept_preds: dict[str, np.ndarray] = {}
    for d in DEPARTMENT_IDS:
        dept_preds[d] = tfidf_bundle["department_clfs"][d].predict(X)

    rel_prob = clf_probs[:, 1] if clf_probs.ndim == 2 and clf_probs.shape[1] >= 2 else rel_pred.astype(float)
    out: list[dict[str, Any]] = []
    for i in range(len(rows)):
        is_rel = int(rel_pred[i])
        if is_rel == 0:
            out.append(
                {
                    "is_relevant": 0,
                    "relevance_prob": float(rel_prob[i]),
                    "tone": "neutral",
                    "categories": {c: 0.0 for c in CATEGORY_IDS},
                    "impact": 0.0,
                    "departments": [],
                }
            )
        else:
            imp = float(imp_pred[i])
            tone = "positive" if imp > 0.2 else ("negative" if imp < -0.2 else "neutral")
            depts = [d for d in DEPARTMENT_IDS if int(dept_preds[d][i]) == 1]
            out.append(
                {
                    "is_relevant": 1,
                    "relevance_prob": float(rel_prob[i]),
                    "tone": tone,
                    "categories": {c: float(cats_pred[c][i]) for c in CATEGORY_IDS},
                    "impact": imp,
                    "departments": depts,
                }
            )
    return out


def _compute_metrics(gold: list[dict[str, Any]], preds: list[dict[str, Any]]) -> dict[str, Any]:
    y_rel_true = np.array([g["is_relevant"] for g in gold], dtype=int)
    y_rel_pred = np.array([p["is_relevant"] for p in preds], dtype=int)
    y_rel_prob = np.array([float(p.get("relevance_prob", p["is_relevant"])) for p in preds], dtype=float)

    tp = int(np.sum((y_rel_pred == 1) & (y_rel_true == 1)))
    fp = int(np.sum((y_rel_pred == 1) & (y_rel_true == 0)))
    tn = int(np.sum((y_rel_pred == 0) & (y_rel_true == 0)))
    fn = int(np.sum((y_rel_pred == 0) & (y_rel_true == 1)))
    neg = max(1, tn + fp)
    fpr = fp / neg
    roc_auc = float(roc_auc_score(y_rel_true, y_rel_prob)) if len(np.unique(y_rel_true)) >= 2 else 0.0

    y_tone_true = [g["tone"] for g in gold]
    y_tone_pred = [p["tone"] for p in preds]

    y_imp_true = np.array([g["impact"] for g in gold], dtype=float)
    y_imp_pred = np.array([p["impact"] for p in preds], dtype=float)
    sp = spearmanr(y_imp_true, y_imp_pred).statistic
    spearman_val = 0.0 if np.isnan(sp) else float(sp)

    rel_mask = y_rel_true == 1
    if int(np.sum(rel_mask)) >= 2:
        sp_rel = spearmanr(y_imp_true[rel_mask], y_imp_pred[rel_mask]).statistic
        rel_imp_metrics = {
            "count": int(np.sum(rel_mask)),
            "mae": round(float(mean_absolute_error(y_imp_true[rel_mask], y_imp_pred[rel_mask])), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_imp_true[rel_mask], y_imp_pred[rel_mask]))), 4),
            "spearman": 0.0 if np.isnan(sp_rel) else round(float(sp_rel), 4),
        }
    else:
        rel_imp_metrics = {"count": 0, "mae": 0.0, "rmse": 0.0, "spearman": 0.0}

    cat_maes: dict[str, float] = {}
    for c in CATEGORY_IDS:
        yt = np.array([g["categories"][c] for g in gold], dtype=float)
        yp = np.array([p["categories"][c] for p in preds], dtype=float)
        cat_maes[c] = round(float(mean_absolute_error(yt, yp)), 4)

    y_dept_true = np.array([[1 if d in g["departments"] else 0 for d in DEPARTMENT_IDS] for g in gold], dtype=int)
    y_dept_pred = np.array([[1 if d in p["departments"] else 0 for d in DEPARTMENT_IDS] for p in preds], dtype=int)
    subset_acc = float(accuracy_score(y_dept_true, y_dept_pred))

    return {
        "noise_filter": {
            "f1": round(float(f1_score(y_rel_true, y_rel_pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_rel_true, y_rel_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_rel_true, y_rel_pred, zero_division=0)), 4),
            "fpr": round(float(fpr), 4),
            "roc_auc": round(roc_auc, 4),
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        },
        "tone": {
            "macro_f1": round(float(f1_score(y_tone_true, y_tone_pred, average="macro", zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_tone_true, y_tone_pred)), 4),
        },
        "impact": {
            "mae": round(float(mean_absolute_error(y_imp_true, y_imp_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_imp_true, y_imp_pred))), 4),
            "spearman": round(spearman_val, 4),
        },
        "impact_relevant_only": rel_imp_metrics,
        "categories": {
            "mae_avg": round(float(np.mean(list(cat_maes.values()))), 4),
            "by_category_mae": cat_maes,
        },
        "departments": {
            "micro_f1": round(float(f1_score(y_dept_true, y_dept_pred, average="micro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y_dept_true, y_dept_pred, average="macro", zero_division=0)), 4),
            "subset_accuracy": round(subset_acc, 4),
            "avg_true_depts": round(float(np.mean(np.sum(y_dept_true, axis=1))), 2),
            "avg_pred_depts": round(float(np.mean(np.sum(y_dept_pred, axis=1))), 2),
        },
    }


def evaluate_models(
    golden_path: Path,
    artifacts_dir: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    art_dir = artifacts_dir or settings.resolved_artifacts_dir
    out_path = output_path or (settings.resolved_processed_dir / "metrics_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gold = load_labeled_jsonl(golden_path)
    scorer = Level1Scorer(artifacts_dir=art_dir)

    t0 = time.perf_counter()
    c1_preds = scorer.score_batch(gold, use_llm=False, apply_rules=True)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(gold))

    c1_pure_preds = scorer.score_batch(gold, use_llm=False, apply_rules=False)
    c1_pure_metrics = _compute_metrics(gold, c1_pure_preds)

    c1_metrics = _compute_metrics(gold, c1_preds)
    c1_metrics["latency_ms_per_item"] = round(elapsed_ms, 2)

    tfidf_path = art_dir / "tfidf_baseline.joblib"
    tfidf_metrics: dict[str, Any] = {}
    if tfidf_path.exists():
        tfidf_bundle = joblib.load(tfidf_path)
        t1 = time.perf_counter()
        tf_preds = _score_tfidf_baseline(tfidf_bundle, gold)
        tf_ms = ((time.perf_counter() - t1) * 1000.0) / max(1, len(gold))
        tfidf_metrics = _compute_metrics(gold, tf_preds)
        tfidf_metrics["latency_ms_per_item"] = round(tf_ms, 2)

    kpi_targets = {
        "noise_f1_min": 0.90,
        "noise_fpr_max": 0.05,
        "tone_macro_f1_min": 0.85,
        "impact_mae_max": 0.75,
        "impact_spearman_min": 0.85,
        "departments_micro_f1_min": 0.80,
    }
    kpi_passed = {
        "noise_f1": c1_metrics["noise_filter"]["f1"] >= kpi_targets["noise_f1_min"],
        "noise_fpr": c1_metrics["noise_filter"]["fpr"] < kpi_targets["noise_fpr_max"],
        "tone_macro_f1": c1_metrics["tone"]["macro_f1"] >= kpi_targets["tone_macro_f1_min"],
        "impact_mae": c1_metrics["impact"]["mae"] <= kpi_targets["impact_mae_max"],
        "impact_spearman": c1_metrics["impact"]["spearman"] >= kpi_targets["impact_spearman_min"],
        "departments_micro_f1": c1_metrics["departments"]["micro_f1"] >= kpi_targets["departments_micro_f1_min"],
    }

    report = {
        "golden_path": str(golden_path),
        "golden_count": len(gold),
        "model_version": scorer.model_version,
        "cv_summary": scorer.bundle.get("cv_summary", {}),
        "contour1": c1_metrics,
        "contour1_pure_ml": c1_pure_metrics,
        "tfidf_baseline": tfidf_metrics,
        "kpi_targets": kpi_targets,
        "kpi_passed": kpi_passed,
    }
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return report


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate Contour 1 and TF-IDF baseline on golden set.")
    parser.add_argument("--golden", type=Path, default=settings.resolved_manual_dir / "golden_test.jsonl")
    parser.add_argument("--artifacts-dir", type=Path, default=settings.resolved_artifacts_dir)
    parser.add_argument("--output", type=Path, default=settings.resolved_processed_dir / "metrics_report.json")
    args = parser.parse_args()

    report = evaluate_models(golden_path=args.golden, artifacts_dir=args.artifacts_dir, output_path=args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
