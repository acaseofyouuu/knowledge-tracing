"""Learn which past question/outcome pairs predict first attempts on other questions."""

from dataclasses import dataclass
from functools import cache
import json
from random import Random

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from experiments import catboost_accuracy as cat
from experiments.common_errors import audit
from experiments.profile_accuracy import scores
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.mastery_model import MasteryModel
from src.prediction_examples import target_question

MODEL = cat.DIRECTORY / "temporal_transfer.joblib"
REPORT = cat.ROOT / "reports" / "temporal_transfer.json"
WINDOWS = (0, 25, 4)


def vocabulary(histories):
    keys = sorted({a["item_id"] for seq in histories.values() for a in seq})
    return {q: i for i, q in enumerate(keys)}


@dataclass
class Tape:
    items: np.ndarray
    labels: np.ndarray
    previous: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    scales: list

    @classmethod
    def build(cls, histories, index):
        lengths = np.array([len(s) for s in histories.values() if s], dtype=int)
        ends = lengths.cumsum()
        starts = np.repeat(ends-lengths, lengths)
        ends = np.repeat(ends, lengths)
        rows = [a for s in histories.values() for a in s]
        items = np.array([index.get(a["item_id"], len(index)) for a in rows], dtype=int)
        # An unrevealed target is permitted only at the end of a single inference prefix.
        labels = np.array([a.get("correct", 0) for a in rows], dtype=float)
        t = np.arange(len(rows))
        scales = []
        for window in WINDOWS:
            left = np.maximum(starts, t-window) if window else starts
            right = np.minimum(ends, t+window+1) if window else ends
            scales.append((left, right, (6+t-left)**-.5))
        return cls(items, labels, 2*items+labels.astype(int), starts, ends, scales)

    def mask(self):
        return np.arange(len(self.labels)) != self.starts


def prefix(a):
    return np.concatenate((np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)))


def split_parameters(theta, m, rank):
    keys = theta[m:m+2*m*rank].reshape(2*m, rank)
    queries = theta[m+2*m*rank:].reshape(len(WINDOWS), m, rank)
    return theta[:m], keys, queries


def evaluate(tape, params, gradient=False):
    bias, keys, queries = params
    m, rank = queries.shape[1:]
    q = tape.items
    t = np.arange(len(q))
    cumulative = prefix(keys[tape.previous])
    contexts = []
    logits = bias[q].copy()
    for query, (left, _, scale) in zip(queries, tape.scales):
        context = (cumulative[t] - cumulative[left]) * scale[:, None]
        logits += (context * query[q]).sum(axis=1)
        contexts.append(context)
    if not gradient:
        return expit(logits)
    mask = tape.mask()
    err = (expit(logits)-tape.labels) * mask
    loss = (np.logaddexp(0, logits[mask]) - logits[mask]*tape.labels[mask]).sum()
    key_grad = np.zeros_like(keys)
    query_grad = []
    for context, query, (_, right, scale) in zip(contexts, queries, tape.scales):
        query_grad.append(np.stack([np.bincount(q, err*c, minlength=m) for c in context.T], axis=1))
        adjoint = prefix((err*scale)[:, None] * query[q])
        future_gradient = adjoint[right] - adjoint[t+1]
        key_grad += np.stack([np.bincount(tape.previous, v, minlength=2*m)
                              for v in future_gradient.T], axis=1)
    return loss, np.concatenate((np.bincount(q, err, minlength=m), key_grad.ravel(), np.ravel(query_grad)))


def fit(tape, index, rank, penalty):
    m = len(index)+1
    n = np.bincount(tape.items, minlength=m)
    h = np.bincount(tape.items, tape.labels, minlength=m)
    bias = logit((h+5*tape.labels.mean())/(n+5))
    rng = np.random.default_rng(71)
    origin = np.r_[bias, np.zeros((2+len(WINDOWS))*m*rank)]
    theta = origin.copy()
    theta[m:] = rng.normal(0, .08, len(theta)-m)
    regularizer = np.full(len(theta), penalty)
    regularizer[:m] = 2.
    def objective(theta):
        loss, grad = evaluate(tape, split_parameters(theta, m, rank), gradient=True)
        gap = theta-origin
        return loss + .5*np.dot(gap, regularizer*gap), grad + regularizer*gap
    result = minimize(objective, theta, jac=True, method="L-BFGS-B", options={"maxiter": 90, "ftol": 1e-8})
    params = split_parameters(result.x, m, rank)
    # Map unseen items and outcomes to neutral embeddings.
    params[1][-2:] = 0
    params[2][:, -1] = 0
    return params


def mix(base, transfer, weight, policy, p_item, length):
    active = np.ones_like(base, dtype=bool)
    if policy == "medium_first_priority":
        active = (p_item >= .35) & (p_item < .85)
    elif policy == "long_history":
        active = length >= 50
    return base + active * weight * (transfer-base)


def item_rates(tape, m):
    n = np.bincount(tape.items, minlength=m)
    h = np.bincount(tape.items, tape.labels, minlength=m)
    return (h+8*tape.labels.mean())/(n+8)


@cache
def _bundle():
    return joblib.load(MODEL)


def predict(history, target):
    baseline, index, params, rates, selected = _bundle()
    t = Tape.build({0: [*history, target_question(target)]}, index)
    base = baseline.probability(history, target)
    return float(mix(base, evaluate(t, params)[-1], selected["weight"], selected["policy"],
                     rates[t.items[-1]], len(history)))


def main():
    train = read_course_splits(DEFAULT_DATA_PATH, TRAIN_SHEET)[TRAIN_SHEET].histories
    ids = sorted(train)
    Random(436).shuffle(ids)
    held = set(ids[:len(ids)//3])
    learn = {k:v for k,v in train.items() if k not in held}
    tune = {k:v for k,v in train.items() if k in held}
    index = vocabulary(learn)
    tr, te = Tape.build(learn,index), Tape.build(tune,index)
    mask = te.mask()
    rates = item_rates(tr,len(index)+1)[te.items[mask]]
    age = (np.arange(len(te.items))-te.starts)[mask]
    base, truth = MasteryModel.fit(learn).score_histories(tune)
    np.testing.assert_array_equal(truth, te.labels[mask])
    options = []
    for rank, penalty in ((4,12), (8,8), (12,4)):
        params = fit(tr,index,rank,penalty)
        transfer = evaluate(te,params)[mask]
        for weight in (.25,.5,.75,1.):
            for policy in ("all","medium_first_priority","long_history"):
                p = mix(base, transfer, weight, policy, rates, age)
                options.append(dict(rank=rank, penalty=penalty, weight=weight, policy=policy, **scores(truth,p)))
        print("Finished training holdout",rank,flush=True)
    selected = max(options, key=lambda c:(c["correct"], c["auc"]))
    print("Chosen on training holdout",selected,flush=True)
    index = vocabulary(train)
    tr = Tape.build(train,index)
    params = fit(tr,index,selected["rank"],selected["penalty"])
    rates = item_rates(tr,len(index)+1)
    baseline = MasteryModel.load()
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump((baseline,index,params,rates,selected),MODEL,compress=3)
    _bundle.cache_clear()
    val = read_course_splits(DEFAULT_DATA_PATH, VALIDATION_SHEET)[VALIDATION_SHEET].histories
    assert train.keys().isdisjoint(val)
    _, common, _, y = audit(val)
    te = Tape.build(val,index)
    mask = te.mask()
    base_val, y2 = baseline.score_histories(val)
    np.testing.assert_array_equal(y,y2)
    age = (np.arange(len(te.items))-te.starts)[mask]
    p = mix(base_val,evaluate(te,params)[mask],selected["weight"],selected["policy"],rates[te.items[mask]],age)
    right, old = (p>=.5)==y, (base_val>=.5)==y
    offset, deltas, sizes = 0, [], []
    for seq in val.values():
        n = len(seq)-1
        if n<1:
            continue
        for i in {1,max(1,n//2),n}:
            np.testing.assert_allclose(predict(seq[:i],target_question(seq[i])),p[offset+i-1],rtol=0,atol=1e-9)
        deltas.append(int(right[offset:offset+n].sum()-old[offset:offset+n].sum()))
        sizes.append(n)
        offset += n
    draws = np.random.default_rng(42).integers(len(sizes),size=(3000,len(sizes)))
    shifts = np.asarray(deltas)[draws].sum(axis=1)/np.asarray(sizes)[draws].sum(axis=1)
    result = dict(holdout_students=len(tune), holdout_baseline=scores(truth,base), selected=selected,
                  threshold=.5, validation_targets=len(y), baseline=scores(y,base_val), candidate=scores(y,p),
                  common_fixed=int((right & common).sum()), common_total=int(common.sum()),
                  corrected=int((right & ~old).sum()), introduced=int((~right & old).sum()),
                  paired_student_bootstrap_interval=np.quantile(shifts,[.025,.975]).tolist())
    REPORT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
