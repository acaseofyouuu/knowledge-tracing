from functools import cache

from src.history_model import MODEL_PATH, HistoryLogistic
from src.prediction_examples import HistoryAnswer, TargetQuestion


@cache
def _model() -> HistoryLogistic:
    return HistoryLogistic.load(MODEL_PATH)


def predict(history: list[HistoryAnswer], target: TargetQuestion) -> float:
    """Predict the probability of a correct answer to the target question."""
    return _model().probability(history, target)
