from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from preprocessing.clean_text import SklearnTextCleaner, join_subject_body


@dataclass
class TrainConfig:
    data_csv: str = "data/emails.csv"
    model_dir: str = "model"
    artifact_name: str = "model.pkl"
    metrics_name: str = "metrics.json"
    confusion_matrix_png: str = "confusion_matrix.png"
    test_size: float = 0.2
    random_state: int = 42
    max_features: int = 50000
    ngram_range: Tuple[int, int] = (1, 2)
    min_df: int = 2
    # Char ngrams help catch obfuscations like "fr£e", "cl1ck", short URLs, etc.
    char_ngram_range: Tuple[int, int] = (3, 5)
    tune_hyperparams: bool = True


def _load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"subject", "body", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset must include columns {sorted(required)}. Missing: {sorted(missing)}")
    df = df.dropna(subset=["label"]).copy()
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")
    df["text"] = [join_subject_body(s, b) for s, b in zip(df["subject"], df["body"])]
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    return df


def _make_pipeline(
    model_name: str,
    max_features: int,
    ngram_range: Tuple[int, int],
    min_df: int,
    char_ngram_range: Tuple[int, int],
) -> Pipeline:
    word_vec = TfidfVectorizer(
        analyzer="word",
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=char_ngram_range,
        min_df=1,
        sublinear_tf=True,
    )
    feats = FeatureUnion([("word", word_vec), ("char", char_vec)])

    if model_name == "logreg":
        clf = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            n_jobs=None,
        )
    elif model_name == "nb":
        clf = MultinomialNB()
    else:
        raise ValueError("model_name must be one of: logreg, nb")

    return Pipeline([("clean", SklearnTextCleaner()), ("feats", feats), ("clf", clf)])


def _maybe_tune(pipe: Pipeline, model_name: str, X_train: np.ndarray, y_train: np.ndarray, random_state: int) -> tuple[Pipeline, Dict]:
    """
    Light hyperparameter tuning with CV. Skips if dataset too small for CV.
    Returns (best_pipeline, tuning_details).
    """
    classes, counts = np.unique(y_train, return_counts=True)
    min_class = int(counts.min()) if len(counts) else 0
    # Need at least 2 folds and at least 2 samples per class to stratify.
    if min_class < 2:
        return pipe.fit(X_train, y_train), {"tuned": False, "reason": "dataset too small for CV"}

    n_splits = min(5, min_class)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    if model_name == "logreg":
        param_grid = {
            "clf__C": [0.5, 1.0, 2.0, 4.0],
        }
    else:
        param_grid = {
            "clf__alpha": [0.25, 0.5, 1.0],
        }

    gs = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=None,
        refit=True,
    )
    gs.fit(X_train, y_train)
    return gs.best_estimator_, {
        "tuned": True,
        "cv_folds": n_splits,
        "best_params": gs.best_params_,
        "best_score_f1_macro": float(gs.best_score_),
    }


def _evaluate(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> Dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    }


def _save_confusion_matrix_png(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def train_and_compare(cfg: TrainConfig) -> Dict:
    df = _load_dataset(cfg.data_csv)
    X = df["text"].values
    y = df["label"].values
    labels = sorted(pd.unique(y).tolist())

    stratify = y if len(labels) > 1 else None
    # If the dataset is small, stratified splitting can fail (needs >= #classes samples in test set).
    if stratify is not None:
        n_samples = len(y)
        test_n = int(np.ceil(cfg.test_size * n_samples)) if cfg.test_size < 1 else int(cfg.test_size)
        if test_n < len(labels):
            stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=stratify,
    )

    results: Dict[str, Dict] = {}
    best_name = None
    best_f1 = -1.0
    best_pipe: Pipeline | None = None
    best_tuning: Dict | None = None

    for name in ("logreg", "nb"):
        pipe = _make_pipeline(name, cfg.max_features, cfg.ngram_range, cfg.min_df, cfg.char_ngram_range)
        if cfg.tune_hyperparams:
            pipe, tuning = _maybe_tune(pipe, name, X_train, y_train, cfg.random_state)
        else:
            pipe.fit(X_train, y_train)
            tuning = {"tuned": False, "reason": "tuning disabled"}
        y_pred = pipe.predict(X_test)
        metrics = _evaluate(y_test, y_pred, labels=labels)
        results[name] = {**metrics, "tuning": tuning}
        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            best_name = name
            best_pipe = pipe
            best_tuning = tuning

    assert best_pipe is not None and best_name is not None

    model_dir = Path(cfg.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / cfg.artifact_name
    joblib.dump(
        {
            "pipeline": best_pipe,
            "labels": labels,
            "best_model": best_name,
            "train_config": asdict(cfg),
        },
        artifact_path,
    )

    metrics_out = {
        "best_model": best_name,
        "labels": labels,
        "best_model_tuning": best_tuning,
        "results": results,
    }
    (model_dir / cfg.metrics_name).write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")

    # Save confusion matrix for the best model
    best_y_pred = best_pipe.predict(X_test)
    _save_confusion_matrix_png(y_test, best_y_pred, labels, model_dir / cfg.confusion_matrix_png)

    return metrics_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.getenv("EMAIL_DATA_CSV", "data/emails.csv"))
    ap.add_argument("--model-dir", default=os.getenv("MODEL_DIR", "model"))
    ap.add_argument("--test-size", type=float, default=float(os.getenv("TEST_SIZE", "0.2")))
    ap.add_argument("--min-df", type=int, default=int(os.getenv("MIN_DF", "2")))
    args = ap.parse_args()

    cfg = TrainConfig(data_csv=args.data, model_dir=args.model_dir, test_size=args.test_size, min_df=args.min_df)
    metrics = train_and_compare(cfg)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

