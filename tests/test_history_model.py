import unittest
from typing import Literal

from src.history_model import RECENT_WINDOW, HistoryState, iter_training_features
from src.prediction_examples import HistoryAnswer


def answer(item_id: int, correct: Literal[0, 1], skills: list[int]) -> HistoryAnswer:
    return {"item_id": item_id, "kc_ids": skills, "correct": correct}


class HistoryFeaturesTests(unittest.TestCase):
    def test_current_label_changes_only_later_features(self) -> None:
        first = answer(1, 0, [3])
        target_correct = answer(2, 1, [3, 4])
        target_incorrect = answer(2, 0, [3, 4])
        last = answer(3, 0, [3])

        correct_rows = list(iter_training_features([first, target_correct, last]))
        incorrect_rows = list(iter_training_features([first, target_incorrect, last]))

        self.assertEqual(len(correct_rows), 2)
        self.assertEqual(correct_rows[0][0], incorrect_rows[0][0])
        self.assertNotEqual(correct_rows[0][1], incorrect_rows[0][1])
        self.assertGreater(correct_rows[1][0]["skill_mean_rate"], incorrect_rows[1][0]["skill_mean_rate"])

    def test_keeps_all_target_skills_and_deduplicates_repeated_skill_ids(self) -> None:
        state = HistoryState()
        state.observe(answer(1, 1, [3, 3, 4]))
        features = state.features({"item_id": 2, "kc_ids": [3, 4, 4]})

        self.assertEqual(features["skill:3"], 0.5)
        self.assertEqual(features["skill:4"], 0.5)
        self.assertAlmostEqual(features["skill_mean_rate"], 2 / 3)

    def test_recent_rate_uses_only_the_last_ten_answers(self) -> None:
        state = HistoryState()
        state.observe(answer(1, 1, [3]))
        for index in range(RECENT_WINDOW):
            state.observe(answer(index + 2, 0, [3]))

        features = state.features({"item_id": 25, "kc_ids": [3]})
        self.assertAlmostEqual(features["recent_rate"], 1 / (RECENT_WINDOW + 2))
        self.assertGreater(features["history_rate"], features["recent_rate"])
