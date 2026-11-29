import unittest

from src.evaluate import score_predictions


class ScorePredictionsTests(unittest.TestCase):
    def test_rank_ties_receive_half_credit(self) -> None:
        predictions = [(0.4, 0), (0.6, 1), (0.6, 0), (0.6, 1)]
        self.assertEqual(score_predictions(predictions), {"predictions": 4, "auc": 0.75, "acc": 0.75})

    def test_classifies_half_as_correct(self) -> None:
        predictions = [(0.5, 1), (0.4, 0)]
        self.assertEqual(score_predictions(predictions), {"predictions": 2, "auc": 1.0, "acc": 1.0})

    def test_auc_requires_both_classes(self) -> None:
        with self.assertRaisesRegex(ValueError, "both positive and negative"):
            score_predictions([(0.6, 1)])
