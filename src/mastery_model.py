from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from catboost import CatBoostClassifier
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from experiments import catboost_accuracy as cat
from experiments import state_accuracy as mastery
from src.prediction_examples import HistoryAnswer, TargetQuestion

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "mastery.joblib"


@dataclass
class MasteryModel:
    tree: CatBoostClassifier
    counts: dict
    states: dict
    state_weight: float

    @classmethod
    def fit(cls, histories):
        # Fixed configuration selected on held-out training students.
        x, y, counts = cat.training_matrix(histories)
        tree = cat.classifier(depth=8, iterations=300).fit(x, y)
        with threadpool_limits(limits=2):
            states = mastery.train_states(histories, k=8)
        return cls(tree, counts, states, .25)

    def save(self, path=MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
        try:
            joblib.dump(self, temporary, compress=3)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path=MODEL_PATH):
        return joblib.load(path)

    def probability(self, history: list[HistoryAnswer], target: TargetQuestion) -> float:
        row = deque(cat.student_rows(history, self.counts, target), maxlen=1)[0]
        tree_p = self.tree.predict_proba(cat.frame([row]), thread_count=1)[0, 1]
        state_p = deque(mastery.state_probabilities(history, self.states, target), maxlen=1)[0]
        return float(tree_p + self.state_weight * (state_p - tree_p))

    def score_histories(self, histories):
        rows, labels = cat.matrix(histories, self.counts)
        tree_p = self.tree.predict_proba(rows, thread_count=4)[:, 1]
        state_p = mastery.batch(histories, self.states)
        return tree_p + self.state_weight * (state_p - tree_p), np.asarray(labels)
