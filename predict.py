from collections.abc import Sequence
from typing import Literal, TypedDict


class AnswerRecord(TypedDict):
    item_id: int
    kc_id: int
    correct: Literal[0, 1]
    timestamp: int


def predict(sequence: Sequence[AnswerRecord]) -> float:
    """Estimate the next-answer probability from past correctness."""
    correct_count = sum(record["correct"] for record in sequence)
    return (correct_count + 1) / (len(sequence) + 2)
