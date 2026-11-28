import unittest

from predict import AnswerRecord, predict


class PredictTests(unittest.TestCase):
    def test_empty_history_returns_neutral_probability(self) -> None:
        self.assertEqual(predict([]), 0.5)

    def test_downweights_small_histories_with_smoothing(self) -> None:
        history: list[AnswerRecord] = [
            {"item_id": 101, "kc_id": 12, "correct": 1, "timestamp": 1700000000},
            {"item_id": 102, "kc_id": 12, "correct": 0, "timestamp": 1700000060},
            {"item_id": 103, "kc_id": 24, "correct": 1, "timestamp": 1700000120},
        ]

        self.assertAlmostEqual(predict(history), 0.6)

    def test_one_correct_answer_does_not_mean_certainty(self) -> None:
        history: list[AnswerRecord] = [
            {"item_id": 101, "kc_id": 12, "correct": 1, "timestamp": 1700000000},
        ]

        self.assertAlmostEqual(predict(history), 2 / 3)
