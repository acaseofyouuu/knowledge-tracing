import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from baseline.item_rate import ItemRate
from predict import predict
from src.history_model import HistoryLogistic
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


class PredictTests(unittest.TestCase):
    def test_uses_history_and_target(self) -> None:
        correct: list[HistoryAnswer] = [{"item_id": 30, "kc_ids": [2], "correct": 1}]
        incorrect: list[HistoryAnswer] = [{"item_id": 30, "kc_ids": [2], "correct": 0}]
        model = HistoryLogistic(-1.0, {"history_rate": 2.0, "item:10": 0.9})

        with patch("predict._model", return_value=model):
            target = {"item_id": 999, "kc_ids": [999]}
            self.assertLess(predict(incorrect, target), predict(correct, target))
            self.assertLess(predict(correct, target), predict(correct, {"item_id": 10, "kc_ids": [2]}))

    def test_handles_unseen_target_without_history_or_skills(self) -> None:
        with patch("predict._model", return_value=HistoryLogistic(0.0, {"item:10": -1.0})):
            self.assertEqual(predict([], {"item_id": 999, "kc_ids": []}), 0.5)

    def test_round_trips_history_model_parameters(self) -> None:
        model = HistoryLogistic(0.7, {"history_rate": 1.2, "item:20": 0.8})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "models" / "history_logistic.json"
            model.save(path)
            self.assertEqual(HistoryLogistic.load(path), model)
