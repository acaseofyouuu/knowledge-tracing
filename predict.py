from functools import cache

from src.mastery_model import MasteryModel
from src import pace_model
from src.prediction_examples import HistoryAnswer, TargetQuestion, target_question


@cache
def _model() -> MasteryModel:
    return MasteryModel.load()


def predict(history: list[HistoryAnswer], target: TargetQuestion) -> float:
    """Predict the probability of a correct answer to the target question."""
    question = target_question(target)
    basic = _model().probability(history, question)
    return pace_model.probability(history, question, basic)
