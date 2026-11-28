import unittest
from typing import Literal

from predict import AnswerRecord
from src.prediction_examples import iter_prediction_examples, split_student_histories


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
    def test_excludes_target_answer_and_future_records(self) -> None:
        first = answer(1, 1)
        second = answer(2, 0)
        third = answer(3, 1)

        self.assertEqual(
            list(iter_prediction_examples([first, second, third])),
            [([], 1), ([first], 0), ([first, second], 1)],
        )

    def test_truncates_to_most_recent_records(self) -> None:
        history = [answer(index) for index in range(5)]

        examples = list(iter_prediction_examples(history, max_history=2))

        self.assertEqual(examples[-1], (history[2:4], 1))

    def test_rejects_nonpositive_history_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_history"):
            list(iter_prediction_examples([], max_history=0))
