"""Unit tests for model loading, prediction output, and GUI preset validation."""

import unittest

from src.app import SAMPLE_PRESETS, build_payload_from_vars
from src.config import BEST_MODEL_PATH
from src.predict import SatisfactionPredictor


class TestPredictionAndAppLogic(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = SatisfactionPredictor(BEST_MODEL_PATH)

    def test_satisfied_preset_predicts_satisfied(self) -> None:
        payload = build_payload_from_vars(SAMPLE_PRESETS["satisfied_business"])
        result = self.predictor.predict_passenger(payload)
        self.assertEqual(result.predicted_class, 1)
        self.assertEqual(result.label, "Satisfied")
        self.assertGreater(result.satisfied_probability, 0.85)

    def test_dissatisfied_preset_predicts_dissatisfied(self) -> None:
        payload = build_payload_from_vars(SAMPLE_PRESETS["dissatisfied_eco"])
        result = self.predictor.predict_passenger(payload)
        self.assertEqual(result.predicted_class, 0)
        self.assertEqual(result.label, "Neutral or Dissatisfied")
        self.assertGreater(result.dissatisfied_probability, 0.85)

    def test_missing_field_raises_value_error(self) -> None:
        payload = dict(SAMPLE_PRESETS["satisfied_business"])
        payload["Age"] = ""
        with self.assertRaises(ValueError):
            self.predictor.predict_passenger(payload)


if __name__ == "__main__":
    unittest.main()
