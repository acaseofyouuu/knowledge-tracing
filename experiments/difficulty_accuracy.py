"""Select a boosted history model with or without question-transition statistics."""

from collections import deque
from functools import cache
import json
from random import Random

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.profile_accuracy import ROOT, scores
from experiments.sequence_accuracy import NUMERIC, count_contexts, features
from sklearn.ensemble import HistGradientBoostingClassifier
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.history_model import HistoryLogistic, MODEL_PATH
from src.prediction_examples import iter_prediction_examples

ARTIFACT = ROOT / "data" / "accuracy-experiment" / "difficulty.joblib"
REPORT = ROOT / "reports" / "difficulty_accuracy.json"


def matrix(histories, counts, exclude=None):
    blocks, truth = [], []
    for seq in histories.values():
        if len(seq) > 1:
            x, y = zip(*features(seq, counts, exclude or {}))
            blocks.append(np.asarray(x, dtype=np.float32))
            truth.extend(y)
    return np.vstack(blocks), np.array(truth)


def preparation(train):
    ids = sorted(train)
    Random(42).shuffle(ids)
    counts = dict(count_contexts(train))
    blocks, labels = [], []
    for fold in range(5):
        held = {s: train[s] for s in ids[fold::5]}
        x, y = matrix(held, counts, count_contexts(held))
        blocks.append(x)
        labels.append(y)
    return np.vstack(blocks), np.concatenate(labels), counts


def fit(x, y):
    n = len(NUMERIC)
    # Both variants use current-question difficulty and difficulty-adjusted past accuracy.
    # The extended variant also uses the previous two questions as context.
    subsets = [list(range(n+2)) + list(range(n+8, x.shape[1])), list(range(x.shape[1]))]
    models = []
    for cols in subsets:
        model = HistGradientBoostingClassifier(
            max_iter=175, max_leaf_nodes=15, min_samples_leaf=90, learning_rate=.065,
            l2_regularization=5, categorical_features=[len(cols)-1], early_stopping=False, random_state=42,
        )
        models.append((cols, model.fit(x[:, cols], y)))
    return models


def probabilities(models, x):
    return [model.predict_proba(x[:, cols])[:, 1] for cols, model in models]


@cache
def _bundle():
    return joblib.load(ARTIFACT)


def predict(history, target):
    models, weight, counts = _bundle()
    row = deque(features(history, counts, {}, target), maxlen=1)[0][0]
    basic, extended = probabilities(models, np.asarray([row], dtype=np.float32))
    return float((basic + weight * (extended - basic))[0])


def main():
    splits = read_course_splits(DEFAULT_DATA_PATH)
    train, val = splits[TRAIN_SHEET].histories, splits[VALIDATION_SHEET].histories
    ids = sorted(train)
    Random(42).shuffle(ids)
    held = set(ids[:len(ids)//5])
    x, y, counts = preparation({s: h for s, h in train.items() if s not in held})
    xt, yt = matrix({s: h for s, h in train.items() if s in held}, counts)
    basic, extended = probabilities(fit(x, y), xt)
    selection = {w: scores(yt, basic + w * (extended - basic)) for w in (0., .25, .5, .75, 1.)}
    weight = max(selection, key=lambda w: (selection[w]["accuracy"], selection[w]["auc"]))
    x, y, counts = preparation(train)
    models = fit(x, y)
    xv, truth = matrix(val, counts)
    basic, extended = probabilities(models, xv)
    p = basic + weight * (extended - basic)
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((models, weight, counts), ARTIFACT, compress=3)
    _bundle.cache_clear()
    old = HistoryLogistic.load(MODEL_PATH)
    sizes, delta = [], []
    offset = 0
    for seq in val.values():
        n = len(seq) - 1
        if n <= 0:
            continue
        for i in {1, n // 2 or 1, n}:
            target = {k: seq[i][k] for k in ("item_id", "kc_ids")}
            np.testing.assert_allclose(predict(seq[:i], target), p[offset+i-1], rtol=0, atol=1e-10)
        previous = np.array([old.probability(h,t) for h,t,_ in iter_prediction_examples(seq)])
        labels = truth[offset:offset+n]
        delta.append(np.sum((p[offset:offset+n] >= .5) == labels) - np.sum((previous >= .5) == labels))
        sizes.append(n)
        offset += n
    samples = np.random.default_rng(42).integers(len(sizes), size=(3000, len(sizes)))
    shifts = np.array(delta)[samples].sum(axis=1) / np.array(sizes)[samples].sum(axis=1)
    result = {"inner_results": selection, "selected_transition_weight": weight, "holdout_students": len(held),
              "validation_students": len(sizes), "validation_targets": len(truth), "threshold": .5,
              "validation": scores(truth, p), "net_additional_correct_vs_v1": int(sum(delta)),
              "paired_student_bootstrap_95_interval_vs_v1": np.quantile(shifts, [.025, .975]).tolist()}
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
