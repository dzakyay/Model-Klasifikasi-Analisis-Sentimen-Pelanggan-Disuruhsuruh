"""Holdout evaluation and error analysis script for Disuruhsuruh sentiment models."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_pos: np.ndarray,
    review_threshold: float = 0.65,
) -> Dict[str, Any]:
    """Compute binary classification metrics emphasizing Macro F1 and Negative class recall."""
    confidence = np.maximum(y_prob_pos, 1.0 - y_prob_pos)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics: Dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "label_counts": {
            "0_negative": int((y_true == 0).sum()),
            "1_positive": int((y_true == 1).sum()),
        },
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "neg_precision": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "neg_recall": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "neg_f1": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "pos_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "manual_review_rate": round(float((confidence < review_threshold).mean()), 4),
        "confusion_matrix_labels_0_1": cm.tolist(),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob_pos)), 4)
    else:
        metrics["roc_auc"] = None
    return metrics


def evaluate_dataset(
    pipeline: Any,
    df: pd.DataFrame,
    dataset_name: str,
    max_errors_to_log: int = 25,
) -> Dict[str, Any]:
    """Evaluate a fitted pipeline on a dataframe, including per-category breakdown and errors."""
    y_true = df["label"].astype(int).values
    y_pred = pipeline.predict(df["text"].values)
    y_prob_pos = pipeline.predict_proba(df["text"].values)[:, 1]
    confidence = np.maximum(y_prob_pos, 1.0 - y_prob_pos)

    result: Dict[str, Any] = {
        "dataset": dataset_name,
        "overall": compute_metrics(y_true, y_pred, y_prob_pos),
    }

    if "service_category" in df.columns:
        by_cat: Dict[str, Any] = {}
        for cat, sub_idx in df.groupby("service_category").groups.items():
            idx = list(sub_idx)
            by_cat[str(cat)] = compute_metrics(y_true[idx], y_pred[idx], y_prob_pos[idx])
        result["by_service_category"] = by_cat

    errors: List[Dict[str, Any]] = []
    for i in range(len(df)):
        if y_pred[i] != y_true[i]:
            row = df.iloc[i]
            errors.append(
                {
                    "text": str(row["text"]),
                    "true_label": int(y_true[i]),
                    "pred_label": int(y_pred[i]),
                    "prob_positive": round(float(y_prob_pos[i]), 4),
                    "confidence": round(float(confidence[i]), 4),
                    "service_category": str(row["service_category"])
                    if "service_category" in df.columns
                    else None,
                    "source": str(row["source"]) if "source" in df.columns else None,
                }
            )
    result["error_count"] = len(errors)
    result["errors"] = errors[:max_errors_to_log]
    return result


def run_evaluation() -> Dict[str, Any]:
    """Evaluate final augmented model and base-only ablation across all 3 holdout sets."""
    artifacts_dir = ROOT_DIR / "artifacts"
    final_pipe = joblib.load(artifacts_dir / "sentiment_pipeline.joblib")
    base_pipe = joblib.load(artifacts_dir / "sentiment_pipeline_base_only.joblib")

    datasets = {
        "external_test": pd.read_csv(ROOT_DIR / "data" / "sentiment_test_external.csv"),
        "disuruhsuruh_test": pd.read_csv(ROOT_DIR / "data" / "sentiment_test_disuruhsuruh.csv"),
        "tandon_titip_test": pd.read_csv(ROOT_DIR / "data" / "disuruhsuruh_tandon_test.csv"),
    }

    report: Dict[str, Any] = {
        "final_model_with_domain_extra": {},
        "ablation_base_train_only": {},
    }

    for name, df in datasets.items():
        report["final_model_with_domain_extra"][name] = evaluate_dataset(final_pipe, df, name)
        report["ablation_base_train_only"][name] = evaluate_dataset(base_pipe, df, name)

    report_path = artifacts_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Holdout Evaluation Summary ===")
    for model_key in ("ablation_base_train_only", "final_model_with_domain_extra"):
        print(f"\n[{model_key}]")
        for ds_name, res in report[model_key].items():
            ov = res["overall"]
            print(
                f"  {ds_name:20s} | n={ov['n_samples']:3d} | macro_f1={ov['macro_f1']:.4f} | "
                f"acc={ov['accuracy']:.4f} | neg_rec={ov['neg_recall']:.4f} | "
                f"neg_f1={ov['neg_f1']:.4f} | auc={ov['roc_auc']} | errors={res['error_count']}"
            )
    print(f"\nSaved full evaluation report -> {report_path}")
    return report


if __name__ == "__main__":
    run_evaluation()
