import json
from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from math import exp, log1p
from pathlib import Path

from src.prediction_examples import HistoryAnswer, TargetQuestion, target_question

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "history_logistic.json"
RECENT_WINDOW = 10


@dataclass
class Attempts:
    count: int = 0
    correct: int = 0
    last: float = 0.5

    def observe(self, correct: int) -> None:
        self.count += 1
        self.correct += correct
        self.last = float(correct)

    @property
    def rate(self) -> float:
        return (self.correct + 1) / (self.count + 2)


@dataclass
class HistoryState:
    overall: Attempts = field(default_factory=Attempts)
    recent: deque[int] = field(default_factory=lambda: deque(maxlen=RECENT_WINDOW))
    by_item: defaultdict[int, Attempts] = field(default_factory=lambda: defaultdict(Attempts))
    by_skill: defaultdict[int, Attempts] = field(default_factory=lambda: defaultdict(Attempts))

    def observe(self, answer: HistoryAnswer) -> None:
        correct = answer["correct"]
        self.overall.observe(correct)
        self.recent.append(correct)
        self.by_item[answer["item_id"]].observe(correct)
        for skill in set(answer["kc_ids"]):
            self.by_skill[skill].observe(correct)

    def features(self, target: TargetQuestion) -> dict[str, float]:
        item_id = target["item_id"]
        neutral = Attempts()
        item = self.by_item.get(item_id, neutral)
        skills = sorted(set(target["kc_ids"]))
        skill_attempts = [self.by_skill.get(skill, neutral) for skill in skills]
        skill_rates = [attempt.rate for attempt in skill_attempts]

        features = {
            "history_length": log1p(self.overall.count),
            "history_rate": self.overall.rate,
            "recent_rate": (sum(self.recent) + 1) / (len(self.recent) + 2),
            "last_answer": self.overall.last,
            "item_repeats": log1p(item.count),
            "item_history_rate": item.rate,
            "item_last_answer": item.last,
            "skill_practice": log1p(sum(attempt.count for attempt in skill_attempts)),
            "skill_mean_rate": sum(skill_rates) / len(skill_rates) if skill_rates else 0.5,
            "skill_min_rate": min(skill_rates, default=0.5),
            f"item:{item_id}": 1.0,
        }
        for skill in skills:
            features[f"skill:{skill}"] = 1.0 / len(skills)
        return features


def iter_training_features(
    answers: Sequence[HistoryAnswer],
) -> Iterator[tuple[dict[str, float], int]]:
    state = HistoryState()
    for answer in answers:
        if state.overall.count:
            yield state.features(target_question(answer)), answer["correct"]
        state.observe(answer)


@dataclass(frozen=True)
class HistoryLogistic:
    intercept: float
    weights: dict[str, float]

    @classmethod
    def load(cls, path: Path) -> "HistoryLogistic":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["intercept"], data["weights"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"intercept": self.intercept, "weights": self.weights}
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def probability(self, history: Sequence[HistoryAnswer], target: TargetQuestion) -> float:
        state = HistoryState()
        for answer in history:
            state.observe(answer)
        features = state.features(target)
        logit = self.intercept + sum(
            self.weights.get(name, 0.0) * value for name, value in features.items()
        )
        exp_magnitude = exp(-abs(logit))
        return (1.0 if logit >= 0 else exp_magnitude) / (1.0 + exp_magnitude)
