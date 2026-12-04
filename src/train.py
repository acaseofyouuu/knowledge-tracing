from collections.abc import Iterable, Iterator, Sequence

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.history_model import HistoryLogistic, iter_training_features
from src.prediction_examples import HistoryAnswer


def fit_history_model(histories: Iterable[Sequence[HistoryAnswer]]) -> HistoryLogistic:
    labels: list[int] = []

    def feature_rows() -> Iterator[dict[str, float]]:
        for history in histories:
            for features, label in iter_training_features(history):
                labels.append(label)
                yield features

    vectorizer = DictVectorizer()
    matrix = vectorizer.fit_transform(feature_rows())
    estimator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    with threadpool_limits(limits=1):
        estimator.fit(matrix, labels)

    weights = {
        name: float(weight)
        for name, weight in zip(vectorizer.get_feature_names_out(), estimator.coef_[0], strict=True)
    }
    return HistoryLogistic(float(estimator.intercept_[0]), weights)
