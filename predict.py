from functools import cache

from src.mastery_model import MasteryModel
from src.prediction_examples import HistoryAnswer, TargetQuestion


@cache
def _model() -> MasteryModel:
    return MasteryModel.load()


def predict(history: list[HistoryAnswer], target: TargetQuestion) -> float:
    """Predict the probability of a correct answer to the target question."""
    return _model().probability(history, target)
