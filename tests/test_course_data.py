import unittest

from src.course_data import COLUMNS, TRAIN_SHEET, _read_split
from src.prediction_examples import target_question

FIRST = (100, 1, 10, "3|5", 1, "2019-11-03 01:30:00 -0700", "2019-11-03 01:30:01 -0700", 8)
SECOND = (100, 2, 11, "6", 0, "2019-11-03 01:05:02 -0800", "2019-11-03 01:05:01 -0800", 9)


class CourseDataTests(unittest.TestCase):
    def test_historical_times_are_opt_in_and_excluded_from_target(self) -> None:
        timed = _read_split(TRAIN_SHEET, [COLUMNS, FIRST, SECOND], include_history_times=True)
        first = timed.histories[100][0]
        self.assertEqual(first["end_time"].second, 1)
        self.assertEqual(target_question(first), {"item_id": 10, "kc_ids": [3, 5]})

    def test_orders_with_utc_offsets_and_preserves_multiple_skills(self) -> None:
        split = _read_split(TRAIN_SHEET, [COLUMNS, FIRST, SECOND])

        self.assertEqual(split.counts(), {"students": 1, "answers": 2, "negative_durations": 1})
        self.assertEqual(split.histories[100], [
            {"item_id": 10, "kc_ids": [3, 5], "correct": 1},
            {"item_id": 11, "kc_ids": [6], "correct": 0},
        ])

    def test_rejects_missing_step_and_invalid_correctness(self) -> None:
        missing_step = (SECOND[0], 3, *SECOND[2:])
        invalid_correctness = (*SECOND[:4], 2, *SECOND[5:])
        for bad_row, message in ((missing_step, "steps"), (invalid_correctness, "correct")):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, f"{TRAIN_SHEET}:3: .*{message}"):
                    _read_split(TRAIN_SHEET, [COLUMNS, FIRST, bad_row])

    def test_rejects_unsorted_end_times(self) -> None:
        unsorted = (*SECOND[:5], FIRST[5], FIRST[5], 9)
        with self.assertRaisesRegex(ValueError, "ordered by end_time"):
            _read_split(TRAIN_SHEET, [COLUMNS, FIRST, unsorted])
