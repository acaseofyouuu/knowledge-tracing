"""Estimate how much these three predictors can gain from complementary errors."""

from collections import deque
from functools import cache
import json
from random import Random

import joblib
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from experiments import catboost_accuracy as cat
from experiments import difficulty_accuracy as difficulty
from experiments import state_accuracy as state
from experiments.profile_accuracy import scores
from experiments.sequence_accuracy import features
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.mastery_model import MasteryModel
from src.prediction_examples import target_question

MODEL = cat.DIRECTORY / "three_model_blend.joblib"
REPORT = cat.ROOT / "reports" / "blend_headroom.json"


def fit_difficulty(histories):
    x, y, counts = difficulty.preparation(histories)
    return difficulty.fit(x, y)[0], counts


def predictions(histories, main_model, secondary):
    tree_rows, labels = cat.matrix(histories, main_model.counts)
    tree = main_model.tree.predict_proba(tree_rows, thread_count=4)[:, 1]
    mastery = state.batch(histories, main_model.states)
    (columns, estimator), counts = secondary
    x, truth = difficulty.matrix(histories, counts)
    np.testing.assert_array_equal(labels, truth)
    return np.column_stack((tree, mastery, estimator.predict_proba(x[:, columns])[:, 1])), truth


@cache
def _bundle():
    return joblib.load(MODEL)


def predict(history, target):
    main, ((columns, estimator), counts), weights = _bundle()
    row = deque(cat.student_rows(history, main.counts, target), maxlen=1)[0]
    tree = main.tree.predict_proba(cat.frame([row]), thread_count=1)[0, 1]
    mastery = deque(state.state_probabilities(history, main.states, target), maxlen=1)[0]
    row, _ = deque(features(history, counts, {}, target), maxlen=1)[0]
    other = estimator.predict_proba(np.asarray([row], dtype=np.float32)[:, columns])[0, 1]
    return float(np.dot(weights, [tree, mastery, other]))


def main():
    train = read_course_splits(DEFAULT_DATA_PATH, TRAIN_SHEET)[TRAIN_SHEET].histories
    ids = sorted(train)
    Random(105).shuffle(ids)
    blocks, targets = [], []
    for fold in range(3):
        held = set(ids[fold::3])
        learn = {i: h for i, h in train.items() if i not in held}
        tune = {i: h for i, h in train.items() if i in held}
        p, y = predictions(tune, MasteryModel.fit(learn), fit_difficulty(learn))
        blocks.append(p)
        targets.append(y)
        print("Completed student fold", fold + 1, flush=True)
    x, y = np.vstack(blocks), np.concatenate(targets)
    def logloss(w):
        p = np.clip(x @ w, 1e-8, 1-1e-8)
        return -np.mean(y * np.log(p) + (1-y) * np.log1p(-p))
    fit = minimize(logloss, [1/3]*3, bounds=[(0, 1)]*3,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum()-1}], tol=1e-10)
    if not fit.success:
        raise RuntimeError(fit.message)
    weights = fit.x
    main_model = MasteryModel.load()
    secondary = fit_difficulty(train)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((main_model, secondary, weights), MODEL, compress=3)
    _bundle.cache_clear()
    validation = read_course_splits(DEFAULT_DATA_PATH, VALIDATION_SHEET)[VALIDATION_SHEET].histories
    assert train.keys().isdisjoint(validation)
    x, y = predictions(validation, main_model, secondary)
    p = x @ weights
    old = (1-main_model.state_weight)*x[:, 0] + main_model.state_weight*x[:, 1]
    any_right = ((x >= .5) == y[:, None]).any(axis=1)
    delta = ((p >= .5) == y).astype(int) - ((old >= .5) == y).astype(int)
    sizes, changes = [], []
    offset = 0
    for seq in validation.values():
        n = len(seq)-1
        if n < 1:
            continue
        for i in {1, max(1, n//2), n}:
            np.testing.assert_allclose(predict(seq[:i], target_question(seq[i])), p[offset+i-1], atol=1e-10)
        sizes.append(n)
        changes.append(sum(delta[offset:offset+n]))
        offset += n
    samples = np.random.default_rng(105).integers(len(sizes), size=(3000, len(sizes)))
    shifts = np.asarray(changes)[samples].sum(axis=1) / np.asarray(sizes)[samples].sum(axis=1)
    result = {"training_students": len(train), "student_folds": 3, "threshold": .5,
              "weights_catboost_mastery_difficulty": weights.tolist(), "validation_targets": len(y),
              "current_default": scores(y, old), "new_blend": scores(y, p),
              "corrections": int((delta > 0).sum()), "new_errors": int((delta < 0).sum()),
              "paired_student_bootstrap_95_interval": np.quantile(shifts, [.025,.975]).tolist(),
              "all_three_wrong": int((~any_right).sum()),
              "hindsight_best_of_three_correct": int(any_right.sum()),
              "hindsight_best_of_three_acc": float(any_right.mean())}
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
