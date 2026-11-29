import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from baseline.item_rate import ItemRate
from predict import predict
from src.prediction_examples import HistoryAnswer


class ItemRateTests(unittest.TestCase):
    def test_fits_per_item_rates_and_falls_back_to_the_training_rate(self) -> None:
        answers: list[HistoryAnswer] = [
            {"item_id": 10, "kc_ids": [1, 2], "correct": 1},
            {"item_id": 10, "kc_ids": [1, 2], "correct": 0},
            {"item_id": 20, "kc_ids": [2], "correct": 1},
        ]

        model = ItemRate.fit(answers)

        self.assertEqual(model.probability(10), 0.5)
        self.assertEqual(model.probability(20), 1.0)
        self.assertAlmostEqual(model.probability(30), 2 / 3)

    def test_round_trips_model_parameters(self) -> None:
        model = ItemRate(0.7, {10: 0.4, 20: 0.8})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "models" / "item_rate.json"
            model.save(path)
            self.assertEqual(ItemRate.load(path), model)

    def test_predict_uses_the_target_and_returns_a_probability(self) -> None:
        history: list[HistoryAnswer] = [{"item_id": 30, "kc_ids": [2], "correct": 1}]
        with patch("predict._model", return_value=ItemRate(0.7, {10: 0.4})):
            self.assertEqual(predict(history, {"item_id": 10, "kc_ids": [1, 2]}), 0.4)
            probability = predict(history, {"item_id": 20, "kc_ids": [2]})
            self.assertEqual(probability, 0.7)
            self.assertTrue(0 <= probability <= 1)
