from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np

from preprocessing.clean_text import join_subject_body


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: float
    probabilities: Dict[str, float]


def load_artifact(model_path: str = "model/model.pkl") -> Tuple[object, List[str], str]:
    artifact = joblib.load(model_path)
    pipe = artifact["pipeline"]
    labels = artifact["labels"]
    best_model = artifact.get("best_model", "unknown")
    return pipe, labels, best_model


def predict_email(subject: str, body: str, model_path: str = "model/model.pkl") -> PredictionResult:
    pipe, labels, _ = load_artifact(model_path)
    text = join_subject_body(subject, body)

    proba = pipe.predict_proba([text])[0]
    proba = np.asarray(proba, dtype=float)

    # Align probabilities with pipe.classes_
    classes = list(pipe.classes_)
    probs_by_class = {cls: float(p) for cls, p in zip(classes, proba)}

    # Ensure all known labels are present (some datasets can omit classes)
    for lbl in labels:
        probs_by_class.setdefault(lbl, 0.0)

    pred = pipe.predict([text])[0]
    confidence = float(probs_by_class.get(pred, float(np.max(proba))))

    # Normalize to 0..1 if needed
    s = sum(probs_by_class.values())
    if s > 0 and abs(s - 1.0) > 1e-6:
        probs_by_class = {k: v / s for k, v in probs_by_class.items()}
        confidence = float(probs_by_class.get(pred, confidence))

    return PredictionResult(label=str(pred), confidence=confidence, probabilities=probs_by_class)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--body", required=True)
    ap.add_argument("--model", default=os.getenv("MODEL_PATH", "model/model.pkl"))
    args = ap.parse_args()

    if not Path(args.model).exists():
        raise SystemExit(
            f"Model artifact not found at {args.model}. Train first: python -m model.train --data data/emails.csv"
        )

    res = predict_email(args.subject, args.body, model_path=args.model)
    print("Prediction:", res.label)
    print("Confidence:", f"{res.confidence*100:.2f}%")
    print("Probabilities:")
    for k, v in sorted(res.probabilities.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {k}: {v*100:.2f}%")


if __name__ == "__main__":
    main()

