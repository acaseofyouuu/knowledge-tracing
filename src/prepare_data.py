import argparse
import json
from pathlib import Path
from typing import Literal, cast

from predict import AnswerRecord
from src.prediction_examples import StudentHistories, split_student_histories


def load_answer_histories(path: Path) -> StudentHistories:
    """Read normalized JSONL records and group them by student ID."""
    histories: StudentHistories = {}
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue

            try:
                student_id, answer = _parse_answer(line)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error

            histories.setdefault(student_id, []).append(answer)

    if not histories:
        raise ValueError(f"{path}: no answer records")
    return histories


def _parse_answer(line: str) -> tuple[str, AnswerRecord]:
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")

    student_id = value.get("student_id")
    if not isinstance(student_id, str) or not student_id.strip():
        raise ValueError("student_id must be a nonempty string")

    correct = value.get("correct")
    if type(correct) is not int or correct not in (0, 1):
        raise ValueError("correct must be the integer 0 or 1")

    answer: AnswerRecord = {
        "item_id": _required_integer(value, "item_id"),
        "kc_id": _required_integer(value, "kc_id"),
        "correct": cast(Literal[0, 1], correct),
        "timestamp": _required_integer(value, "timestamp"),
    }
    return student_id, answer


def _required_integer(record: dict[str, object], field: str) -> int:
    value = record.get(field)
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer")
    return value


def _counts(histories: StudentHistories) -> dict[str, int]:
    return {
        "students": len(histories),
        "answers": sum(len(history) for history in histories.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and summarize normalized answer records.")
    parser.add_argument("path", type=Path, help="Path to a UTF-8 JSONL file")
    args = parser.parse_args()

    try:
        histories = load_answer_histories(args.path)
        training, validation = split_student_histories(histories)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    counts = {
        "input": _counts(histories),
        "filtered_students": len(histories) - len(training) - len(validation),
        "training": _counts(training),
        "validation": _counts(validation),
    }
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
