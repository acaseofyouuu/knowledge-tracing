import unittest
from datetime import timedelta

import numpy as np

from predict import predict
from experiments.history_pace import pace_rows, statistics
from src import pace_model
from src.mastery_model import MasteryModel
from src.course_data import COLUMNS, TRAIN_SHEET, _read_split
from src.prediction_examples import target_question


class HistoryPaceTests(unittest.TestCase):
    def test_public_interface_matches_batch_with_and_without_historical_times(self):
        basic_rows = [{"item_id": i, "kc_ids": [2], "correct": i % 2} for i in range(4)]
        mixed = [dict(a) for a in basic_rows]
        mixed[1].update(start_time="2021-04-01T12:01:00+00:00", end_time="2021-04-01T12:01:55+00:00")
        for history in (basic_rows, mixed):
            sequences = {0: history}
            base, _ = MasteryModel.load().score_histories(sequences)
            output = pace_model.score_histories(sequences, base)
            for i in range(1, len(history)):
                target = target_question(history[i])
                self.assertAlmostEqual(predict(history[:i], target), output[i-1])
                self.assertAlmostEqual(predict(history[:i], {**target, "correct": 1, "end_time": "invalid"}), output[i-1])
            if history is basic_rows:
                np.testing.assert_array_equal(base, output)

    def test_target_duration_and_outcome_do_not_enter_its_own_features(self):
        rows = [(1, i+1, i+1, "1", i%2, f"2020-05-01 10:0{i}:00 +0000",
                 f"2020-05-01 10:0{i}:20 +0000", i) for i in range(4)]
        seq = _read_split(TRAIN_SHEET, [COLUMNS, *rows], True).histories[1]
        stats = statistics({1: seq})
        original = list(pace_rows(seq, stats))
        altered = [dict(a) for a in seq]
        for a in altered[2:]:
            a["correct"] = 1 - a["correct"]
            a["end_time"] += timedelta(days=3)
        changed = list(pace_rows(altered, stats))
        np.testing.assert_equal(original[:2], changed[:2])
        self.assertNotEqual(original[-1][8], changed[-1][8])
        prefix = list(pace_rows(seq[:2], stats, target_question(seq[2])))
        np.testing.assert_equal(prefix[-1], original[1])
