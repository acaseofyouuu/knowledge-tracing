from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from random import Random
from typing import Literal, NotRequired, TypedDict


class AnswerRecord(TypedDict):
    item_id: int
    kc_id: int
    correct: Literal[0, 1]
    timestamp: int


class TargetQuestion(TypedDict):
    item_id: int
    kc_ids: list[int]


class HistoryAnswer(TargetQuestion):
    correct: Literal[0, 1]
    start_time: NotRequired[datetime | str]
    end_time: NotRequired[datetime | str]


def target_question(answer: HistoryAnswer) -> TargetQuestion:
    return {"item_id": answer["item_id"], "kc_ids": answer["kc_ids"]}


StudentHistories = dict[str, list[AnswerRecord]]


def split_student_histories(
    histories: Mapping[str, Sequence[AnswerRecord]],
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[StudentHistories, StudentHistories]:
    """Filter short histories, order records, and split whole students."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    student_ids = sorted(
        student_id for student_id, history in histories.items() if len(history) >= 15
    )
    if len(student_ids) < 2:
        raise ValueError("At least two students with 15 or more answers are required")

    Random(seed).shuffle(student_ids)
    requested_validation_count = round(len(student_ids) * validation_fraction)
    validation_count = max(1, min(len(student_ids) - 1, requested_validation_count))
    ordered_histories = {
        student_id: sorted(histories[student_id], key=lambda record: record["timestamp"])
        for student_id in student_ids
    }
    training = {
        student_id: ordered_histories[student_id]
        for student_id in student_ids[validation_count:]
    }
    validation = {
        student_id: ordered_histories[student_id]
        for student_id in student_ids[:validation_count]
    }
    return training, validation


def iter_prediction_examples(
    history: Sequence[HistoryAnswer], *, max_history: int | None = None
) -> Iterator[tuple[list[HistoryAnswer], TargetQuestion, Literal[0, 1]]]:
    """Yield past answers, the current question and its separate label."""
    if max_history is not None and max_history < 1:
        raise ValueError("max_history must be positive")

    for target_index in range(1, len(history)):
        start = 0 if max_history is None else max(0, target_index - max_history)
        current = history[target_index]
        yield list(history[start:target_index]), target_question(current), current["correct"]
