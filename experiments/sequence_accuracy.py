"""Evaluate a transition-aware candidate with student-wise cross-fitted statistics."""

import json
from collections import defaultdict, deque
from itertools import chain
from math import log1p
from pathlib import Path
from random import Random

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.history_model import HistoryState
from src.prediction_examples import HistoryAnswer, TargetQuestion, target_question

Histories = dict[int, list[HistoryAnswer]]
Counts = dict[tuple[int, ...], list[int]]
NUMERIC = (
    "history_length", "history_rate", "recent_rate", "last_answer", "item_repeats",
    "item_history_rate", "item_last_answer", "skill_practice", "skill_mean_rate", "skill_min_rate",
)


def context_keys(item: int, past: deque) -> list[tuple[int, ...]]:
    keys = [(item,)]
    if past:
        previous_item, previous_correct = past[-1]
        keys.extend([(item, previous_item), (item, previous_item, previous_correct)])
    if len(past) == 2:
        keys.append((item, *past[0], *past[1]))
    return keys


def count_contexts(histories: Histories) -> Counts:
    counts: Counts = defaultdict(lambda: [0, 0])
    for sequence in histories.values():
        past = deque(maxlen=2)
        for answer in sequence:
            for key in [(), *context_keys(answer["item_id"], past)]:
                counts[key][0] += answer["correct"]
                counts[key][1] += 1
            past.append((answer["item_id"], answer["correct"]))
    return counts


def features(sequence: list[HistoryAnswer], counts: Counts, excluded: Counts, target: TargetQuestion | None = None):
    state = HistoryState()
    past = deque(maxlen=2)
    recent_residuals = deque(maxlen=10)
    residual_sum = 0.0
    last_seen: dict[int, int] = {}
    questions = sequence if target is None else chain(sequence, (target,))
    for index, answer in enumerate(questions):
        pending = index == len(sequence)
        item = answer["item_id"]
        global_hits, global_count = counts[()]
        omit_hits, omit_count = excluded.get((), (0, 0))
        rate = (global_hits - omit_hits + 1) / (global_count - omit_count + 2)
        context = []
        for key in context_keys(item, past):
            hits, count = counts.get(key, (0, 0))
            omit_hits, omit_count = excluded.get(key, (0, 0))
            support = count - omit_count
            rate = (hits - omit_hits + 12 * rate) / (support + 12)
            context.extend([rate, log1p(support)])
        item_rate = context[0]
        while len(context) < 8:
            context.extend([rate, 0.0])
        if index or pending:
            values = state.features(target_question(answer))
            yield [
                *(values[name] for name in NUMERIC), *context,
                residual_sum / (index + 2), sum(recent_residuals) / (len(recent_residuals) + 2),
                log1p(index - last_seen.get(item, -1)), len(answer["kc_ids"]), item,
            ], None if pending else answer["correct"]
        if pending:
            return
        residual = answer["correct"] - item_rate
        residual_sum += residual
        recent_residuals.append(residual)
        state.observe(answer)
        last_seen[item] = index
        past.append((item, answer["correct"]))


def input_conflicts(histories: Histories) -> int:
    """Count unavoidable misses for identical supplied inputs; labels are used only for this audit."""
    prefixes = {}
    outcomes = defaultdict(lambda: [0, 0])
    for sequence in histories.values():
        prefix = 0
        for index, answer in enumerate(sequence):
            question = (answer["item_id"], tuple(answer["kc_ids"]))
            label = answer["correct"]
            if index:
                outcomes[prefix, question][label] += 1
            prefix = prefixes.setdefault((prefix, question, label), len(prefixes) + 1)
    return sum(min(tally) for tally in outcomes.values())


def main() -> None:
    splits = read_course_splits(DEFAULT_DATA_PATH)
    training = splits[TRAIN_SHEET].histories
    validation = splits[VALIDATION_SHEET].histories
    ids = sorted(training)
    Random(42).shuffle(ids)
    total = count_contexts(training)
    rows, labels = [], []
    for fold in range(5):
        students = {key: training[key] for key in ids[fold::5]}
        excluded = count_contexts(students)
        for sequence in students.values():
            for row, label in features(sequence, total, excluded):
                rows.append(row)
                labels.append(label)
    matrix = np.asarray(rows, dtype=np.float32)
    del rows
    model = HistGradientBoostingClassifier(
        max_iter=175, max_leaf_nodes=15, min_samples_leaf=90, learning_rate=0.065,
        l2_regularization=5, categorical_features=[matrix.shape[1] - 1],
        early_stopping=False, random_state=42,
    )
    with threadpool_limits(limits=2):
        model.fit(matrix, labels)
        valid_rows, valid_labels = zip(*(
            example for sequence in validation.values() for example in features(sequence, total, {})
        ))
        probabilities = model.predict_proba(np.asarray(valid_rows, dtype=np.float32))[:, 1]
    correct = int(accuracy_score(valid_labels, probabilities >= 0.5, normalize=False))
    result = {
        "model": "transition_gradient_boosting", "split": "validation", "threshold": 0.5,
        "predictions": len(valid_labels), "correct": correct, "errors": len(valid_labels) - correct,
        "accuracy": correct / len(valid_labels), "auc": float(roc_auc_score(valid_labels, probabilities)),
        "unavoidable_errors_from_identical_inputs": input_conflicts(validation),
    }
    output = json.dumps(result, indent=2)
    (Path(__file__).resolve().parents[1] / "reports" / "sequence_accuracy.json").write_text(
        output + "\n", encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    main()
