"""Training and model selection script for Disuruhsuruh sentiment classification."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing import IndonesianTextNormalizer

MODEL_VERSION = "tfidf-classical-v1.0.0"


def build_feature_union() -> FeatureUnion:
    """Create combined word and subword character n-gram TF-IDF features."""
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=20000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=25000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def get_candidate_models() -> Dict[str, Any]:
    """Return candidate lightweight classifiers suitable for 512 MB RAM deployment."""
    return {
        "logreg_c1": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "logreg_c2": LogisticRegression(C=2.0, max_iter=1000, random_state=42),
        "logreg_c4": LogisticRegression(C=4.0, max_iter=1000, random_state=42),
        "calibrated_linearsvc_c05": CalibratedClassifierCV(
            estimator=LinearSVC(C=0.5, random_state=42),
            cv=3,
            method="sigmoid",
        ),
        "calibrated_linearsvc_c10": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, random_state=42),
            cv=3,
            method="sigmoid",
        ),
        "complement_nb_a05": ComplementNB(alpha=0.5),
    }


def make_pipeline(classifier: Any) -> Pipeline:
    """Construct end-to-end preprocessing -> TF-IDF -> classifier pipeline."""
    return Pipeline(
        steps=[
            ("normalizer", IndonesianTextNormalizer()),
            ("features", build_feature_union()),
            ("clf", classifier),
        ]
    )


def load_training_data(include_extra: bool = True) -> pd.DataFrame:
    """Load primary training corpus and optionally append curated domain reviews."""
    base_df = pd.read_csv(ROOT_DIR / "data" / "sentiment_train.csv")
    base_df["service_category"] = "general"

    if not include_extra:
        return base_df

    extra_path = ROOT_DIR / "data" / "disuruhsuruh_domain_extra_train.csv"
    extra_df = pd.read_csv(extra_path)
    combined = pd.concat([base_df, extra_df], ignore_index=True)
    return combined


def cross_validate_candidates(df: pd.DataFrame, n_splits: int = 5) -> List[Dict[str, Any]]:
    """Run Stratified K-Fold CV across candidate models and return sorted metrics."""
    X = df["text"].values
    y = df["label"].astype(int).values
    strat_key = df["label"].astype(str) + "_" + df["source"].astype(str)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results: List[Dict[str, Any]] = []

    for name, clf in get_candidate_models().items():
        oof_preds = np.zeros(len(df), dtype=int)
        oof_probs = np.zeros(len(df), dtype=float)

        for train_idx, val_idx in skf.split(X, strat_key):
            pipe = make_pipeline(clf)
            pipe.fit(X[train_idx], y[train_idx])
            oof_preds[val_idx] = pipe.predict(X[val_idx])
            oof_probs[val_idx] = pipe.predict_proba(X[val_idx])[:, 1]

        results.append(
            {
                "model_name": name,
                "cv_macro_f1": round(float(f1_score(y, oof_preds, average="macro")), 4),
                "cv_accuracy": round(float(accuracy_score(y, oof_preds)), 4),
                "cv_neg_precision": round(float(precision_score(y, oof_preds, pos_label=0)), 4),
                "cv_neg_recall": round(float(recall_score(y, oof_preds, pos_label=0)), 4),
                "cv_neg_f1": round(float(f1_score(y, oof_preds, pos_label=0)), 4),
                "cv_pos_f1": round(float(f1_score(y, oof_preds, pos_label=1)), 4),
                "cv_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
            }
        )

    results.sort(key=lambda r: (r["cv_macro_f1"], r["cv_neg_f1"], r["cv_roc_auc"]), reverse=True)
    return results


def train_and_save() -> Tuple[str, Dict[str, Any]]:
    """Compare models via 5-fold CV, fit best model on full train set, and persist artifacts."""
    artifacts_dir = ROOT_DIR / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_training_data(include_extra=True)
    cv_results = cross_validate_candidates(train_df, n_splits=5)

    best_entry = cv_results[0]
    best_name = best_entry["model_name"]
    best_clf = get_candidate_models()[best_name]
    best_pipeline = make_pipeline(best_clf)
    best_pipeline.fit(train_df["text"].values, train_df["label"].astype(int).values)

    model_path = artifacts_dir / "sentiment_pipeline.joblib"
    joblib.dump(best_pipeline, model_path, compress=3)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)

    base_only_df = load_training_data(include_extra=False)
    base_pipeline = make_pipeline(get_candidate_models()[best_name])
    base_pipeline.fit(base_only_df["text"].values, base_only_df["label"].astype(int).values)
    base_model_path = artifacts_dir / "sentiment_pipeline_base_only.joblib"
    joblib.dump(base_pipeline, base_model_path, compress=3)

    metadata = {
        "model_version": MODEL_VERSION,
        "selected_model": best_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows_total": int(len(train_df)),
        "train_label_distribution": {
            str(k): int(v) for k, v in train_df["label"].value_counts().to_dict().items()
        },
        "artifact_size_mb": model_size_mb,
        "cv_leaderboard": cv_results,
    }
    metadata_path = artifacts_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== 5-Fold Stratified CV Leaderboard ===")
    for row in cv_results:
        print(
            f"{row['model_name']:26s} | macro_f1={row['cv_macro_f1']:.4f} | "
            f"neg_f1={row['cv_neg_f1']:.4f} | neg_rec={row['cv_neg_recall']:.4f} | "
            f"roc_auc={row['cv_roc_auc']:.4f}"
        )
    print(f"\nSelected model: {best_name} ({model_size_mb} MB) -> {model_path}")
    return best_name, metadata


if __name__ == "__main__":
    train_and_save()
