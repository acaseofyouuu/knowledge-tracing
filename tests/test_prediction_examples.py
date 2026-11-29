import unittest
from typing import Literal

from src.prediction_examples import (
    AnswerRecord,
    HistoryAnswer,
    iter_prediction_examples,
    split_student_histories,
)


def answer(index: int, correct: Literal[0, 1] = 1) -> AnswerRecord:
    return {"item_id": index, "kc_id": 12, "correct": correct, "timestamp": index}


class StudentSplitTests(unittest.TestCase):
    def test_keeps_whole_students_and_orders_eligible_histories(self) -> None:
        long_history = [answer(index) for index in range(15, 0, -1)]
        histories = {f"student_{index}": long_history for index in range(5)}
        histories["short"] = long_history[:14]

        training, validation = split_student_histories(histories)

        self.assertEqual(len(training), 4)
        self.assertEqual(len(validation), 1)
        self.assertTrue(training.keys().isdisjoint(validation))
        self.assertEqual(training.keys() | validation.keys(), histories.keys() - {"short"})
        for ordered_history in (training | validation).values():
            self.assertEqual(ordered_history, list(reversed(long_history)))

    def test_split_does_not_depend_on_input_mapping_order(self) -> None:
        history = [answer(index) for index in range(15)]
        histories = {str(index): history for index in range(10)}
        reversed_histories = dict(reversed(list(histories.items())))

        self.assertEqual(
            split_student_histories(histories, seed=7),
            split_student_histories(reversed_histories, seed=7),
        )

    def test_requires_at_least_two_eligible_students(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least two students"):
            split_student_histories({"short": [answer(1)]})

    def test_rejects_invalid_validation_fraction(self) -> None:
        with self.assertRaisesRegex(ValueError, "validation_fraction"):
            split_student_histories({}, validation_fraction=1)


class PredictionExamplesTests(unittest.TestCase):
    def test_excludes_first_answer_target_label_and_future_records(self) -> None:
        first: HistoryAnswer = {"item_id": 1, "kc_ids": [12], "correct": 1}
        second: HistoryAnswer = {"item_id": 2, "kc_ids": [12, 15], "correct": 0}
        third: HistoryAnswer = {"item_id": 3, "kc_ids": [15], "correct": 1}

        self.assertEqual(list(iter_prediction_examples([first])), [])
        self.assertEqual(
            list(iter_prediction_examples([first, second, third])),
            [
                ([first], {"item_id": 2, "kc_ids": [12, 15]}, 0),
                ([first, second], {"item_id": 3, "kc_ids": [15]}, 1),
            ],
        )

    def test_truncates_to_most_recent_records(self) -> None:
        history: list[HistoryAnswer] = [
            {"item_id": index, "kc_ids": [12], "correct": 1} for index in range(5)
        ]

        examples = list(iter_prediction_examples(history, max_history=2))

        self.assertEqual(examples[-1], (history[2:4], {"item_id": 4, "kc_ids": [12]}, 1))

    def test_rejects_nonpositive_history_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_history"):
            list(iter_prediction_examples([], max_history=0))
