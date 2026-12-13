"""Use prior responses to individual questions to predict a different question."""

import json
from collections import defaultdict, deque
from functools import cache
from itertools import chain
from random import Random

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from experiments import retry_accuracy as retry
from experiments.profile_accuracy import ROOT, estimator, scores
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.history_model import HistoryLogistic, MODEL_PATH
from src.prediction_examples import iter_prediction_examples

ARTIFACT = ROOT / "data" / "accuracy-experiment" / "related_items.joblib"
REPORT = ROOT / "reports" / "related_items.json"


def vocabulary(histories):
    items = sorted({a["item_id"] for seq in histories.values() for a in seq})
    return {item: i for i, item in enumerate(items)}


def item_rows(seq, index, target=None):
    # Per question: exposure, first outcome, and latest outcome, all seen before this step.
    state = np.zeros((len(index), 3), dtype=np.float32)
    for i, a in enumerate(seq if target is None else chain(seq, [target])):
        item = a["item_id"]
        if i or i == len(seq):
            yield item, state.ravel().copy()
        if i == len(seq):
            return
        if item in index:
            row = state[index[item]]
            residual = a["correct"] - 0.7
            if row[0] == 0:
                row[1] = residual
            row[0] = min(2, row[0] + 1)
            row[2] = residual


def group_rows(histories, index):
    grouped = defaultdict(lambda: ([], []))
    for seq in histories.values():
        for (item, row), a in zip(item_rows(seq, index), seq[1:], strict=True):
            grouped[item][0].append(row)
            grouped[item][1].append(a["correct"])
    return {q: (np.vstack(x), np.asarray(y)) for q, (x, y) in grouped.items()}


def fit(grouped, strength):
    models = {}
    for q, (x, y) in grouped.items():
        if np.unique(y).size == 2:
            models[q] = LogisticRegression(C=strength, max_iter=200, solver="lbfgs").fit(x, y)
        else:
            models[q] = (sum(y) + 1) / (len(y) + 2)
    return models


def probabilities(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return np.full(len(x), model)


def batch(histories, models, index, fallback):
    grouped = defaultdict(lambda: ([], []))
    offset = 0
    for seq in histories.values():
        for q, row in item_rows(seq, index):
            grouped[q][0].append(row)
            grouped[q][1].append(offset)
            offset += 1
    p = fallback.copy()
    for q, (x, ids) in grouped.items():
        if q in models:
            p[ids] = probabilities(models[q], np.vstack(x))
    return p


@cache
def _bundle():
    return joblib.load(ARTIFACT)


def predict(history, target):
    bundle = _bundle()
    tree, tally = bundle["retry"]
    row = deque(retry.rows(history, tally, target), maxlen=1)[0]
    base = tree.predict_proba(np.asarray([row], dtype=np.float32))[0, 1]
    q = target["item_id"]
    if q not in bundle["models"]:
        return float(base)
    _, state = deque(item_rows(history, bundle["index"], target), maxlen=1)[0]
    p = probabilities(bundle["models"][q], state.reshape(1, -1))[0]
    return float(base + bundle["weight"] * (p - base))


def main():
    data = read_course_splits(DEFAULT_DATA_PATH)
    train, val = data[TRAIN_SHEET].histories, data[VALIDATION_SHEET].histories
    ids = sorted(train)
    Random(42).shuffle(ids)
    held = set(ids[:len(ids) // 5])
    learn = {s: h for s, h in train.items() if s not in held}
    tune = {s: h for s, h in train.items() if s in held}
    leaves = json.loads(retry.REPORT.read_text())["selected_leaves"]
    x, y, tally = retry.train_matrix(learn)
    tree = estimator(leaves, x.shape[1]).fit(x, y)
    xt, yt = retry.matrix(tune, tally)
    base = tree.predict_proba(xt)[:, 1]
    index = vocabulary(learn)
    grouped = group_rows(learn, index)
    choices = []
    for strength in (0.005, 0.025, 0.125):
        related = batch(tune, fit(grouped, strength), index, base)
        for weight in (0.0, 0.2, 0.4, 0.6):
            choices.append({"C": strength, "weight": weight, **scores(yt, base + weight * (related - base))})
    best = max(choices, key=lambda e: (e["accuracy"], e["auc"]))
    del grouped
    index = vocabulary(train)
    models = fit(group_rows(train, index), best["C"])
    tree, tally = joblib.load(retry.ARTIFACT)
    xv, truth = retry.matrix(val, tally)
    base = tree.predict_proba(xv)[:, 1]
    related = batch(val, models, index, base)
    p = base + best["weight"] * (related - base)
    joblib.dump({"index": index, "models": models, "retry": (tree, tally), "weight": best["weight"]},
                ARTIFACT, compress=3)
    _bundle.cache_clear()
    original = HistoryLogistic.load(MODEL_PATH)
    offset, sizes, delta = 0, [], []
    for seq in val.values():
        n = len(seq) - 1
        if n <= 0:
            continue
        for i in {1, n // 2 or 1, n}:
            target = {k: seq[i][k] for k in ("item_id", "kc_ids")}
            np.testing.assert_allclose(predict(seq[:i], target), p[offset+i-1], atol=1e-10, rtol=0)
        old = np.array([original.probability(h, t) for h, t, _ in iter_prediction_examples(seq)])
        labels = truth[offset:offset+n]
        delta.append(np.sum((p[offset:offset+n] >= .5) == labels) - np.sum((old >= .5) == labels))
        sizes.append(n)
        offset += n
    samples = np.random.default_rng(42).integers(len(sizes), size=(3000, len(sizes)))
    shifts = np.array(delta)[samples].sum(axis=1) / np.array(sizes)[samples].sum(axis=1)
    result = {"best_inner": best, "inner_results": choices, "holdout_students": len(held),
              "validation_students": len(sizes), "validation_targets": len(truth), "threshold": .5,
              "validation": scores(truth, p), "net_additional_correct_vs_v1": int(sum(delta)),
              "paired_student_bootstrap_95_interval_vs_v1": np.quantile(shifts, [.025, .975]).tolist()}
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "inner_results"}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
