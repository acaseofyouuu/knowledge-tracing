import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.prepare_data import load_answer_histories


class LoadAnswerHistoriesTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "answers.jsonl"
        self.record = {
            "student_id": "学生甲",
            "item_id": 100,
            "kc_id": 10,
            "correct": 0,
            "timestamp": 1700000000,
        }

    def test_groups_rows_and_strips_non_history_fields(self) -> None:
        other_student = self.record | {"student_id": "学生乙"}
        next_answer = self.record | {"item_id": 101, "correct": 1, "extra": "ignored"}
        rows = [self.record, other_student, next_answer]
        self.path.write_text(
            "\n\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
            encoding="utf-8-sig",
        )

        histories = load_answer_histories(self.path)

        self.assertEqual(
            histories,
            {
                "学生甲": [
                    {"item_id": 100, "kc_id": 10, "correct": 0, "timestamp": 1700000000},
                    {"item_id": 101, "kc_id": 10, "correct": 1, "timestamp": 1700000000},
                ],
                "学生乙": [
                    {"item_id": 100, "kc_id": 10, "correct": 0, "timestamp": 1700000000},
                ],
            },
        )

    def test_schema_errors_name_the_field_and_line(self) -> None:
        for field, invalid_value in (
            ("student_id", " "),
            ("item_id", True),
            ("kc_id", None),
            ("correct", "1"),
            ("correct", True),
            ("correct", 2),
            ("timestamp", 1.5),
        ):
            with self.subTest(field=field, invalid_value=invalid_value):
                bad_row = self.record | {field: invalid_value}
                rows = f"{json.dumps(self.record)}\n{json.dumps(bad_row)}\n"
                self.path.write_text(rows, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, rf"answers\.jsonl:2: {field}"):
                    load_answer_histories(self.path)

    def test_malformed_json_reports_its_line(self) -> None:
        self.path.write_text("\n{\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"answers\.jsonl:2:"):
            load_answer_histories(self.path)

    def test_rejects_empty_file(self) -> None:
        self.path.write_text("\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no answer records"):
            load_answer_histories(self.path)
