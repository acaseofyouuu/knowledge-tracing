"""Estimate changing mastery with a hidden Markov model and compare a CatBoost blend."""

from collections import deque
from functools import cache
import json
from random import Random

import joblib
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from experiments import catboost_accuracy as cat
from experiments.profile_accuracy import scores
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.history_model import HistoryLogistic, MODEL_PATH
from src.prediction_examples import iter_prediction_examples, target_question

MODEL = cat.DIRECTORY / "mastery-state.joblib"
REPORT = cat.ROOT / "reports" / "state_accuracy.json"


def codes(seq, index):
    previous = {}
    encoded = []
    for answer in seq:
        item, y = answer["item_id"], answer["correct"]
        encoded.append((3 * index.get(item, len(index)) + previous.get(item, -1) + 1, y))
        previous[item] = y
    return np.asarray(encoded, dtype=int).reshape(-1, 2)


def train_states(histories, k):
    items = sorted({a["item_id"] for seq in histories.values() for a in seq})
    index = {q: i for i, q in enumerate(items)}
    ordered = sorted((codes(s, index) for s in histories.values() if s), key=len, reverse=True)
    # Each time slice contains just the students still answering at this point.
    tape = [np.asarray([s[t] for s in ordered if len(s) > t]) for t in range(len(ordered[0]))]
    rows = np.vstack(tape)
    context, y = rows.T
    n_keys = 3 * (len(items) + 1)
    seen = np.bincount(context, minlength=n_keys)
    hits = np.bincount(context, weights=y, minlength=n_keys)
    group = (hits.reshape(-1, 3).sum(axis=1) + 8 * y.mean()) / (seen.reshape(-1, 3).sum(axis=1) + 8)
    prior_rate = (hits + 12 * np.repeat(group, 3)) / (seen + 12)
    emission = expit(logit(prior_rate[:, None]) + np.linspace(-1.9, 1.9, k))
    start = np.full(k, 1/k)
    transition = .94 * np.eye(k) + .06 / k
    for _ in range(25):
        filtered = []
        for t, obs in enumerate(tape):
            keys, labels = obs.T
            probability = emission[keys]
            likelihood = np.where(labels[:, None], probability, 1 - probability)
            prior = filtered[-1][:len(obs)] @ transition if t else start
            alpha = likelihood * prior
            filtered.append(alpha / alpha.sum(axis=1, keepdims=True))
        gammas = [None] * len(tape)
        transitions = np.eye(k) * 8 + .1
        beta = np.ones_like(filtered[-1])
        for t in reversed(range(len(tape))):
            posterior = filtered[t] * beta
            gammas[t] = posterior / posterior.sum(axis=1, keepdims=True)
            if t:
                keys, labels = tape[t].T
                likelihood = np.where(labels[:, None], emission[keys], 1 - emission[keys])
                backward = beta * likelihood
                next_beta = backward @ transition.T
                prev = filtered[t-1][:len(beta)]
                normalizer = np.sum(prev * next_beta, axis=1, keepdims=True)
                transitions += transition * ((prev / normalizer).T @ backward)
                beta = np.ones_like(filtered[t-1])
                beta[:len(next_beta)] = next_beta / next_beta.max(axis=1, keepdims=True)
        start = gammas[0].mean(axis=0)
        transition = transitions / transitions.sum(axis=1, keepdims=True)
        weights = np.vstack(gammas)
        support = np.stack([np.bincount(context, weights=w, minlength=n_keys) for w in weights.T], axis=1)
        correct = np.stack([np.bincount(context, weights=w*y, minlength=n_keys) for w in weights.T], axis=1)
        # Preserve the learned state effect for sparsely observed item/retry combinations.
        state_rate = (correct.sum(axis=0) + 1) / (support.sum(axis=0) + 2)
        pooled = expit(logit(prior_rate[:, None]) + logit(state_rate) - logit(y.mean()))
        emission = (correct + 12 * pooled) / (support + 12)
    return {"index": index, "start": start, "transition": transition, "emission": emission}


def state_probabilities(seq, model, target=None):
    pi = model["start"]
    index = model["index"]
    previous = {}
    for t, answer in enumerate(seq if target is None else [*seq, target]):
        item = answer["item_id"]
        key = 3 * index.get(item, len(index)) + previous.get(item, -1) + 1
        emission = model["emission"][key]
        if t or t == len(seq):
            yield pi @ emission
        if t == len(seq):
            return
        y = answer["correct"]
        previous[item] = y
        posterior = pi * (emission if y else 1 - emission)
        pi = (posterior / posterior.sum()) @ model["transition"]


def batch(histories, model):
    return np.fromiter((p for seq in histories.values() for p in state_probabilities(seq, model)), float)


@cache
def _bundle():
    return joblib.load(MODEL)


def predict(history, target):
    model, weight = _bundle()
    base = cat.predict(history, target)
    state = deque(state_probabilities(history, model, target), maxlen=1)[0]
    return float(base + weight * (state - base))


def main():
    train = read_course_splits(DEFAULT_DATA_PATH, TRAIN_SHEET)[TRAIN_SHEET].histories
    ids = sorted(train)
    Random(42).shuffle(ids)
    held = set(ids[:len(ids)//5])
    learn, tune = ({i: h for i, h in train.items() if (i in held) == take_held} for take_held in (False, True))
    params = json.loads(cat.REPORT.read_text())["selected"]
    x, y, tally = cat.training_matrix(learn)
    tree = cat.classifier(params["depth"], params["iterations"]).fit(x, y)
    xt, yt = cat.matrix(tune, tally)
    base = tree.predict_proba(xt, thread_count=4)[:, 1]
    candidates = []
    for k in (4, 8):
        state = batch(tune, train_states(learn, k))
        for weight in (0., .25, .5, .75, 1.):
            candidates.append({"states": k, "state_weight": weight, **scores(yt, base + weight * (state - base))})
    chosen = max(candidates, key=lambda c: (c["accuracy"], c["auc"]))
    print("Selected from training:", chosen, flush=True)
    model = train_states(train, chosen["states"])
    weight = chosen["state_weight"]
    joblib.dump((model, weight), MODEL, compress=3)
    _bundle.cache_clear()
    val = read_course_splits(DEFAULT_DATA_PATH, VALIDATION_SHEET)[VALIDATION_SHEET].histories
    if not train.keys().isdisjoint(val):
        raise ValueError("Students occur in both splits")
    tree, tally = cat._bundle()
    xv, yv = cat.matrix(val, tally)
    base = tree.predict_proba(xv, thread_count=4)[:, 1]
    state = batch(val, model)
    p = base + weight * (state - base)
    old = HistoryLogistic.load(MODEL_PATH)
    sizes, delta, offset = [], [], 0
    for seq in val.values():
        n = len(seq) - 1
        if n < 1:
            continue
        for i in {1, max(1, n//2), n}:
            np.testing.assert_allclose(predict(seq[:i], target_question(seq[i])), p[offset+i-1],
                                       rtol=0, atol=1e-10)
        original = np.array([old.probability(h, t) for h, t, _ in iter_prediction_examples(seq)])
        labels = yv[offset:offset+n]
        delta.append(np.sum((p[offset:offset+n] >= .5) == labels) - np.sum((original >= .5) == labels))
        sizes.append(n)
        offset += n
    samples = np.random.default_rng(42).integers(len(sizes), size=(3000, len(sizes)))
    shifts = np.array(delta)[samples].sum(axis=1) / np.array(sizes)[samples].sum(axis=1)
    result = {"inner_results": candidates, "selected": chosen, "holdout_students": len(held),
              "validation_students": len(val), "validation_targets": len(yv), "threshold": .5,
              "validation": scores(yv, p), "catboost_only": scores(yv, base), "state_only": scores(yv, state),
              "net_additional_correct_vs_v1": int(sum(delta)),
              "paired_student_bootstrap_95_interval_vs_v1": np.quantile(shifts, [.025,.975]).tolist()}
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["validation"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
