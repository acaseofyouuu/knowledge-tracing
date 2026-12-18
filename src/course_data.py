from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Literal, cast
from zipfile import ZipFile

from openpyxl import load_workbook

from src.prediction_examples import HistoryAnswer

DEFAULT_DATA_PATH = Path("知识追踪_学生用.zip")
TRAIN_SHEET = "训练集"
VALIDATION_SHEET = "验证集"
COLUMNS = (
    "student_id", "step", "item_id", "kc_ids", "correct",
    "start_time", "end_time", "transaction_id",
)


@dataclass
class CourseSplit:
    histories: dict[int, list[HistoryAnswer]]
    negative_durations: int

    def counts(self) -> dict[str, int]:
        return {
            "students": len(self.histories),
            "answers": sum(len(history) for history in self.histories.values()),
            "negative_durations": self.negative_durations,
        }


def read_course_splits(path: Path, *sheet_names: str, include_history_times: bool = False) -> dict[str, CourseSplit]:
    """Read the course's fixed student splits from an XLSX file or its student ZIP."""
    workbook = load_workbook(_xlsx_source(path), read_only=True, data_only=True)
    try:
        splits = {
            name: _read_split(name, workbook[name].values, include_history_times)
            for name in (sheet_names or (TRAIN_SHEET, VALIDATION_SHEET))
        }
    finally:
        workbook.close()

    if TRAIN_SHEET in splits and VALIDATION_SHEET in splits:
        training = splits[TRAIN_SHEET].histories
        validation = splits[VALIDATION_SHEET].histories
        if not training.keys().isdisjoint(validation):
            raise ValueError("A student appears in both the training and validation sheets")
    return splits


def _xlsx_source(path: Path) -> Path | BytesIO:
    if path.suffix.lower() != ".zip":
        return path
    with ZipFile(path) as archive:
        workbooks = [
            name for name in archive.namelist()
            if name.lower().endswith(".xlsx") and not name.startswith("__MACOSX/")
        ]
        if len(workbooks) != 1:
            raise ValueError(f"{path}: expected exactly one student workbook")
        return BytesIO(archive.read(workbooks[0]))


def _read_split(sheet: str, rows: Iterable[tuple[object, ...]], include_history_times: bool = False) -> CourseSplit:
    rows = iter(rows)
    header = next(rows, ())
    if any(header.count(column) != 1 for column in COLUMNS):
        raise ValueError(f"{sheet}: expected each course column exactly once")
    column_indices = [header.index(column) for column in COLUMNS]

    histories: dict[int, list[HistoryAnswer]] = {}
    previous_keys: dict[int, tuple[datetime, int]] = {}
    negative_durations = 0

    for row_number, row in enumerate(rows, 2):
        if all(cell is None for cell in row):
            continue
        try:
            fields = dict(zip(COLUMNS, (row[index] for index in column_indices), strict=True))
            student_id = _integer(fields, "student_id")
            step = _integer(fields, "step")
            transaction_id = _integer(fields, "transaction_id")
            start_time = _timestamp(fields["start_time"])
            end_time = _timestamp(fields["end_time"])
            correct = _integer(fields, "correct")
            if correct not in (0, 1):
                raise ValueError("correct must be 0 or 1")

            history = histories.setdefault(student_id, [])
            if step != len(history) + 1:
                raise ValueError("student steps must start at 1 and increase by one")
            key = end_time, transaction_id
            previous_key = previous_keys.get(student_id)
            if previous_key is not None and key <= previous_key:
                raise ValueError("student answers must be ordered by end_time and transaction_id")

            history.append({
                "item_id": _integer(fields, "item_id"),
                "kc_ids": _skills(fields["kc_ids"]),
                "correct": cast(Literal[0, 1], correct),
            })
            if include_history_times:
                history[-1]["start_time"] = start_time
                history[-1]["end_time"] = end_time
            previous_keys[student_id] = key
            negative_durations += start_time > end_time
        except (IndexError, ValueError) as error:
            raise ValueError(f"{sheet}:{row_number}: {error}") from error

    if not histories:
        raise ValueError(f"{sheet}: no answer records")
    return CourseSplit(histories, negative_durations)


def _integer(fields: dict[str, object], column: str) -> int:
    value = fields[column]
    if type(value) is not int:
        raise ValueError(f"{column} must be an integer")
    return value


def _skills(value: object) -> list[int]:
    if not isinstance(value, str):
        raise ValueError("kc_ids must contain pipe-separated integer IDs")
    try:
        return [int(part) for part in value.split("|")]
    except ValueError as error:
        raise ValueError("kc_ids must contain pipe-separated integer IDs") from error


def _timestamp(value: object) -> datetime:
    if isinstance(value, str):
        # The course strings contain a space before the UTC offset.
        timestamp = datetime.fromisoformat(value.replace(" -", "-").replace(" +", "+"))
        if timestamp.tzinfo is not None:
            return timestamp
    raise ValueError("start_time and end_time must carry a UTC offset")
