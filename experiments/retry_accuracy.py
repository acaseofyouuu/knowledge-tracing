"""Evaluate item difficulty conditional on previous attempts at that item."""

from collections import defaultdict, deque
from functools import cache
import json
from math import log1p
from random import Random

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.profile_accuracy import ROOT, estimator, scores
from experiments.sequence_accuracy import NUMERIC
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.history_model import HistoryLogistic, HistoryState, MODEL_PATH
from src.prediction_examples import iter_prediction_examples

ARTIFACT = ROOT / "data" / "accuracy-experiment" / "retry.joblib"
REPORT = ROOT / "reports" / "retry_accuracy.json"


def attempts(seq, target=None):
    seen = {}
    for step, answer in enumerate(seq if target is None else [*seq, target]):
        item = answer["item_id"]
        n, first, last, previous_step = seen.get(item, (0, -1, -1, -1))
        gap = step - previous_step if n else 0
        yield answer, n, first, last, gap
        if step < len(seq):
            label = answer["correct"]
            seen[item] = (n + 1, first if n else label, label, step)


def keys(item, n, first, last, gap):
    age = sum(gap > boundary for boundary in (1, 4, 20))
    return [(), (item,), (item, last), (item, last, min(n, 4)), (item, last, min(n, 4), first, age)]


def counts(histories):
    tally = defaultdict(lambda: [0, 0])
    for seq in histories.values():
        for answer, n, first, last, gap in attempts(seq):
            for key in keys(answer["item_id"], n, first, last, gap):
                tally[key][0] += answer["correct"]
                tally[key][1] += 1
    return dict(tally)


def rows(seq, tally, target=None):
    state = HistoryState()
    by_attempt = defaultdict(lambda: [0., 0])
    by_skill = defaultdict(lambda: [0., 0])
    recent = deque(maxlen=20)
    past_residual, total_retries = 0., 0
    for step, (answer, n, first, last, gap) in enumerate(attempts(seq, target)):
        item = answer["item_id"]
        rate, priors = 0.5, []
        for key in keys(item, n, first, last, gap):
            hits, support = tally.get(key, (0, 0))
            rate = (hits + 12 * rate) / (support + 12)
            priors.append(rate)
        skills = set(answer["kc_ids"])
        skill_values = [by_skill[s][0] / (by_skill[s][1] + 4) for s in skills]
        group_sum, group_n = by_attempt[last]
        if step or step == len(seq):
            base = state.features(answer)
            yield [*(base[k] for k in NUMERIC), *priors[1:], log1p(gap), first,
                   past_residual / (step + 4), group_sum / (group_n + 4),
                   total_retries / (step + 1), sum(v[1] for v in recent) / (len(recent) + 1),
                   sum(v[0] for v in recent) / (len(recent) + 3),
                   sum(skill_values) / max(1, len(skill_values)), min(skill_values, default=0.),
                   len(skills), item]
        if step == len(seq):
            return
        residual = answer["correct"] - rate
        by_attempt[last][0] += residual
        by_attempt[last][1] += 1
        for s in skills:
            by_skill[s][0] += residual
            by_skill[s][1] += 1
        recent.append((residual, n > 0))
        past_residual += residual
        total_retries += n > 0
        state.observe(answer)


def matrix(histories, tally):
    blocks, labels = [], []
    for seq in histories.values():
        if len(seq) > 1:
            blocks.append(np.asarray(list(rows(seq, tally)), dtype=np.float32))
            labels.extend(a["correct"] for a in seq[1:])
    return np.vstack(blocks), np.array(labels)


def train_matrix(histories):
    students = sorted(histories)
    Random(71).shuffle(students)
    blocks, labels = [], []
    for fold in range(5):
        ids = set(students[fold::5])
        tally = counts({s: h for s, h in histories.items() if s not in ids})
        block, truth = matrix({s: h for s, h in histories.items() if s in ids}, tally)
        blocks.append(block)
        labels.append(truth)
    return np.vstack(blocks), np.concatenate(labels), counts(histories)


@cache
def _bundle():
    return joblib.load(ARTIFACT)


def predict(history, target):
    model, tally = _bundle()
    row = deque(rows(history, tally, target), maxlen=1)[0]
    return float(model.predict_proba(np.asarray([row], dtype=np.float32))[0, 1])


def main():
    data = read_course_splits(DEFAULT_DATA_PATH)
    train, validation = data[TRAIN_SHEET].histories, data[VALIDATION_SHEET].histories
    ids = sorted(train)
    Random(42).shuffle(ids)
    held = set(ids[:len(ids) // 5])
    x, y, tally = train_matrix({s: h for s, h in train.items() if s not in held})
    xt, yt = matrix({s: h for s, h in train.items() if s in held}, tally)
    selection = {}
    for leaves in (8, 15, 31):
        fitted = estimator(leaves, x.shape[1]).fit(x, y)
        selection[leaves] = scores(yt, fitted.predict_proba(xt)[:, 1])
    best = max(selection, key=lambda k: (selection[k]["accuracy"], selection[k]["auc"]))
    x, y, tally = train_matrix(train)
    model = estimator(best, x.shape[1]).fit(x, y)
    xv, yv = matrix(validation, tally)
    p = model.predict_proba(xv)[:, 1]
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((model, tally), ARTIFACT, compress=3)
    _bundle.cache_clear()
    original = HistoryLogistic.load(MODEL_PATH)
    sizes, deltas = [], []
    offset = 0
    for seq in validation.values():
        if len(seq) < 2:
            continue
        n = len(seq) - 1
        for i in {1, n // 2 or 1, n}:
            target = {k: seq[i][k] for k in ("item_id", "kc_ids")}
            np.testing.assert_allclose(predict(seq[:i], target), p[offset+i-1], atol=1e-12, rtol=0)
        previous = np.array([original.probability(h, t) for h, t, _ in iter_prediction_examples(seq)])
        truth = yv[offset:offset+n]
        deltas.append(np.sum((p[offset:offset+n] >= .5) == truth) - np.sum((previous >= .5) == truth))
        sizes.append(n)
        offset += n
    samples = np.random.default_rng(42).integers(len(sizes), size=(3000, len(sizes)))
    shifts = np.array(deltas)[samples].sum(axis=1) / np.array(sizes)[samples].sum(axis=1)
    result = {"inner_results": selection, "selected_leaves": best, "holdout_students": len(held),
              "threshold": .5, "validation_students": len(sizes), "validation_targets": len(yv),
              "validation": scores(yv, p), "net_additional_correct_vs_v1": int(sum(deltas)),
              "paired_student_bootstrap_95_interval_vs_v1": np.quantile(shifts, [.025, .975]).tolist()}
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
