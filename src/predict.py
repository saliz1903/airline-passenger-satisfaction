"""Inference helper and CLI entry point for passenger satisfaction prediction."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH, FEATURE_COLUMNS, SATISFACTION_LABELS
from src.preprocessing import encode_passenger_features


@dataclass
class PredictionResult:
    """Structured prediction returned by the classifier."""

    predicted_class: int
    label: str
    satisfied_probability: float
    dissatisfied_probability: float

    @property
    def confidence(self) -> float:
        return max(self.satisfied_probability, self.dissatisfied_probability)


class SatisfactionPredictor:
    """Loads a saved classifier and runs validated single or batch predictions."""

    def __init__(self, model_path: Path | str = BEST_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at '{self.model_path}'. "
                "Run 'python -m src.train' first to generate the model."
            )
        self.model = joblib.load(self.model_path)

    def predict_passenger(self, passenger_data: dict[str, Any]) -> PredictionResult:
        """Validate raw passenger survey fields and predict satisfaction."""
        features_df = encode_passenger_features(passenger_data)
        return self.predict_encoded_dataframe(features_df)[0]

    def predict_encoded_dataframe(self, X: pd.DataFrame) -> list[PredictionResult]:
        """Predict satisfaction for an already-encoded dataframe aligned to FEATURE_COLUMNS."""
        aligned = X.reindex(columns=FEATURE_COLUMNS, fill_value=0)
        preds = self.model.predict(aligned)
        probas = self.model.predict_proba(aligned)

        results: list[PredictionResult] = []
        for pred, prob in zip(preds, probas):
            cls_idx = int(pred)
            results.append(
                PredictionResult(
                    predicted_class=cls_idx,
                    label=SATISFACTION_LABELS[cls_idx],
                    dissatisfied_probability=float(prob[0]),
                    satisfied_probability=float(prob[1]),
                )
            )
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict passenger satisfaction from JSON input.")
    parser.add_argument("--input-json", type=str, required=True, help="Path to passenger JSON file.")
    parser.add_argument("--model-path", type=str, default=str(BEST_MODEL_PATH))
    args = parser.parse_args()

    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    predictor = SatisfactionPredictor(args.model_path)
    result = predictor.predict_passenger(payload)
    print(
        json.dumps(
            {
                "label": result.label,
                "predicted_class": result.predicted_class,
                "satisfied_probability": round(result.satisfied_probability, 4),
                "confidence": round(result.confidence, 4),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
