import argparse
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

from baseline.item_rate import MODEL_PATH as BASELINE_PATH, ItemRate
from src.course_data import DEFAULT_DATA_PATH, VALIDATION_SHEET, read_course_splits
from src.evaluate import score_predictions
from src.history_model import MODEL_PATH, HistoryLogistic, HistoryState
from src.prediction_examples import HistoryAnswer, TargetQuestion, iter_prediction_examples

HISTORY_LIMITS = (None, 20, 50, 100)
LONG_HISTORY_CUTOFF = 100


@dataclass(frozen=True)
class Mistake:
    history: list[HistoryAnswer]
    target: TargetQuestion
    probability: float
    label: int


def compare_histories(
    histories: Iterable[Sequence[HistoryAnswer]],
    model: HistoryLogistic,
    baseline: ItemRate,
) -> dict[str, object]:
    scores: dict[int | None, list[tuple[float, int]]] = {cap: [] for cap in HISTORY_LIMITS}
    long_scores: dict[int | None, list[tuple[float, int]]] = {cap: [] for cap in HISTORY_LIMITS}
    shortened: Counter[int | None] = Counter()
    confusion: Counter[tuple[int, int]] = Counter()
    mistakes: dict[int, Mistake] = {}
    long_labels: set[int] = set()

    for student in histories:
        for history, target, label in iter_prediction_examples(student):
            full = model.probability(history, target)
            long_history = len(history) > LONG_HISTORY_CUTOFF
            if long_history:
                long_labels.add(label)

            for cap in HISTORY_LIMITS:
                probability = full
                if cap is not None and len(history) > cap:
                    probability = model.probability(history[-cap:], target)
                    shortened[cap] += 1
                scores[cap].append((probability, label))
                if long_history:
                    long_scores[cap].append((probability, label))

            predicted = int(full >= 0.5)
            confusion[label, predicted] += 1
            if predicted != label:
                prior = mistakes.get(label)
                if prior is None or abs(full - label) > abs(prior.probability - label):
                    mistakes[label] = Mistake(history, target, full, label)

    long_history_scores = [
        {"history_limit": cap, **score_predictions(long_scores[cap])}
        for cap in HISTORY_LIMITS
    ] if len(long_labels) == 2 else []

    return {
        "split": "validation",
        "model": "history_logistic",
        "full_validation": [
            {"history_limit": cap, "truncated": shortened[cap], **score_predictions(scores[cap])}
            for cap in HISTORY_LIMITS
        ],
        "histories_over_100": long_history_scores,
        "full_history_confusion": {
            "true_positive": confusion[1, 1],
            "true_negative": confusion[0, 0],
            "false_positive": confusion[0, 1],
            "false_negative": confusion[1, 0],
        },
        "error_examples": [summarize_mistake(case, model, baseline) for case in mistakes.values()],
    }


def summarize_mistake(
    case: Mistake, model: HistoryLogistic, baseline: ItemRate,
) -> dict[str, object]:
    state = HistoryState()
    for answer in case.history:
        state.observe(answer)
    features = state.features(case.target)
    item_id = case.target["item_id"]
    past_item = state.by_item.get(item_id)
    terms: Counter[str] = Counter()
    for name, value in features.items():
        if name.startswith(("item:", "skill:")):
            group = "target_identity"
        elif name.startswith("item_"):
            group = "same_item_history"
        elif name.startswith("skill_"):
            group = "skill_history"
        else:
            group = "overall_history"
        terms[group] += model.weights.get(name, 0.0) * value

    return {
        "label": case.label,
        "probability": round(case.probability, 6),
        "baseline_probability": round(baseline.probability(item_id), 6),
        "history_answers": state.overall.count,
        "history_correct": state.overall.correct,
        "recent_answers": len(state.recent),
        "recent_correct": sum(state.recent),
        "prior_attempts_on_item": past_item.count if past_item else 0,
        "prior_correct_on_item": past_item.correct if past_item else 0,
        "prior_skill_rate": round(features["skill_mean_rate"], 6),
        "target_skills": len(set(case.target["kc_ids"])),
        "intercept": round(model.intercept, 6),
        "logit_terms": {name: round(value, 6) for name, value in terms.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare history windows and summarize validation errors.")
    parser.add_argument(
        "data", type=Path, nargs="?", default=DEFAULT_DATA_PATH,
        help="Path to the course XLSX file or student ZIP",
    )
    args = parser.parse_args()
    try:
        model = HistoryLogistic.load(MODEL_PATH)
        baseline = ItemRate.load(BASELINE_PATH)
        validation = read_course_splits(args.data, VALIDATION_SHEET)[VALIDATION_SHEET]
        results = compare_histories(validation.histories.values(), model, baseline)
        print(json.dumps(results, indent=2))
    except (BadZipFile, KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
