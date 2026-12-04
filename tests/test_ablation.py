import unittest

from baseline.item_rate import ItemRate
from src.ablation import compare_histories
from src.history_model import HistoryLogistic
from src.prediction_examples import HistoryAnswer


class CompareHistoriesTests(unittest.TestCase):
    def test_caps_use_the_same_targets_and_shortens_only_longer_histories(self) -> None:
        answers: list[HistoryAnswer] = [
            {"item_id": i, "kc_ids": [3], "correct": 1 if i % 2 else 0}
            for i in range(103)
        ]
        model = HistoryLogistic(0.0, {"history_length": 1.0})

        result = compare_histories([answers], model, ItemRate(0.5, {}))

        full_validation = result["full_validation"]
        self.assertEqual([row["history_limit"] for row in full_validation], [None, 20, 50, 100])
        self.assertEqual([row["predictions"] for row in full_validation], [102] * 4)
        self.assertEqual([row["truncated"] for row in full_validation], [0, 82, 52, 2])
        long_history = result["histories_over_100"]
        self.assertEqual([row["predictions"] for row in long_history], [2] * 4)
        self.assertEqual(long_history[-1]["auc"], 0.5)

    def test_reports_the_most_confident_miss_in_each_direction_without_ids(self) -> None:
        answers: list[HistoryAnswer] = [
            {"item_id": 11, "kc_ids": [3], "correct": 1},
            {"item_id": 12, "kc_ids": [3], "correct": 0},
            {"item_id": 13, "kc_ids": [4], "correct": 1},
            {"item_id": 21, "kc_ids": [3], "correct": 0},
            {"item_id": 22, "kc_ids": [4], "correct": 1},
        ]
        model = HistoryLogistic(0.0, {"item:12": 1.0, "item:13": -1.0, "item:21": 4.0, "item:22": -4.0})
        baseline = ItemRate(0.5, {21: 0.8, 22: 0.3})

        result = compare_histories([answers], model, baseline)

        self.assertEqual(result["full_history_confusion"]["false_positive"], 2)
        self.assertEqual(result["full_history_confusion"]["false_negative"], 2)
        cases = {case["label"]: case for case in result["error_examples"]}
        self.assertEqual(cases[0]["baseline_probability"], 0.8)
        self.assertEqual(cases[1]["baseline_probability"], 0.3)
        for case in cases.values():
            self.assertTrue({"student_id", "item_id", "kc_ids"}.isdisjoint(case))
