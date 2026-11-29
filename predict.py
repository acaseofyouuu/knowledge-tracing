from functools import cache

from baseline.item_rate import MODEL_PATH, ItemRate
from src.prediction_examples import HistoryAnswer, TargetQuestion


@cache
def _model() -> ItemRate:
    return ItemRate.load(MODEL_PATH)


def predict(history: list[HistoryAnswer], target: TargetQuestion) -> float:
    """Return the trained correctness rate for the target item."""
    return _model().probability(target["item_id"])
