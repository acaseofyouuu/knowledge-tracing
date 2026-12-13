"""Learn cohort-specific question difficulty; infer cohort from preceding question order."""

from collections import deque
from functools import cache
import json
from random import Random

import joblib
import numpy as np
from openpyxl import load_workbook
from scipy.special import expit, logit, softmax
from threadpoolctl import threadpool_limits

from experiments import catboost_accuracy as cat
from experiments import state_accuracy as state
from experiments.common_errors import audit
from experiments.profile_accuracy import scores
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, _xlsx_source, read_course_splits
from src.mastery_model import MasteryModel
from src.prediction_examples import target_question

MODEL = cat.DIRECTORY / "cohort-difficulty.joblib"
REPORT = cat.ROOT / "reports" / "cohort_accuracy.json"


def training_years():
    workbook = load_workbook(_xlsx_source(DEFAULT_DATA_PATH), read_only=True, data_only=True)
    try:
        rows = workbook[TRAIN_SHEET].values
        header = next(rows)
        sid, step, time = (header.index(k) for k in ("student_id", "step", "start_time"))
        return {r[sid]: int(str(r[time])[:4]) for r in rows if r[step] == 1}
    finally:
        workbook.close()


def fit_groups(histories, years, shared):
    groups = sorted({years[s] for s in histories})
    index = shared["index"]
    m = len(index)+1
    transitions = np.zeros((len(groups),m,m))
    prior = np.zeros(len(groups))
    start, transition, emission = shared["start"], shared["transition"], shared["emission"]
    counts = np.zeros((len(groups), *emission.shape))
    hits = np.zeros_like(counts)
    for s, seq in histories.items():
        g = groups.index(years[s])
        prior[g] += 1
        events = state.codes(seq,index)
        q = events[:,0]//3
        np.add.at(transitions[g], (np.r_[m-1,q[:-1]],q), 1)
        # Posterior state responsibilities for fitting item effects in training students.
        likelihoods = np.where(events[:,1,None], emission[events[:,0]], 1-emission[events[:,0]])
        filtered = np.zeros_like(likelihoods)
        pi = start
        for t, obs in enumerate(likelihoods):
            a = pi*obs
            filtered[t] = a/a.sum()
            pi = filtered[t] @ transition
        beta = np.ones_like(start)
        for t in reversed(range(len(events))):
            gamma = filtered[t] * beta
            gamma /= gamma.sum()
            key, label = events[t]
            counts[g,key] += gamma
            hits[g,key] += gamma*label
            beta = transition @ (likelihoods[t]*beta)
            beta /= beta.max()
    freq = transitions.sum(axis=1) + 1.
    freq /= freq.sum(axis=1,keepdims=True)
    pooled = transitions.sum(axis=0) + .1
    pooled /= pooled.sum(axis=1, keepdims=True)
    # Temper question-order evidence since contiguous questions are strongly correlated.
    next_item = transitions + 8*pooled + 3*freq[:,None,:]
    next_item /= next_item.sum(axis=2,keepdims=True)
    # Shrink the cohort's shared item-difficulty shift and its state-specific effects separately.
    expected = (counts*emission).sum(axis=2)
    observed = hits.sum(axis=2)
    support = counts.sum(axis=2)
    anchor = emission @ start
    shift = logit((observed+16*anchor)/(support+16))-logit((expected+16*anchor)/(support+16))
    adjusted = expit(logit(emission) + shift[:,:,None])
    rates = (hits+14*adjusted)/(counts+14)
    return dict(index=index, prior=prior/prior.sum(), order=np.log(next_item),
                start=start, transition=transition, rates=rates)


def group_rows(seq, model, target=None):
    index, rates = model["index"], model["rates"]
    group_evidence = np.log(model["prior"])
    pi = np.tile(model["start"], (len(group_evidence),1))
    last = len(index)
    previous = {}
    for t, a in enumerate(seq if target is None else [*seq,target]):
        item = a["item_id"]
        q = index.get(item,len(index))
        group_evidence += .25 * model["order"][:,last,q]
        group_evidence -= group_evidence.max()
        group_evidence = np.maximum(group_evidence, -15.)
        rate = rates[:,3*q+previous.get(item,-1)+1]
        p = (pi*rate).sum(axis=1)
        if t or t == len(seq):
            yield softmax(group_evidence) @ p
        if t == len(seq):
            return
        label = a["correct"]
        post = pi * (rate if label else 1-rate)
        pi = (post/post.sum(axis=1,keepdims=True)) @ model["transition"]
        previous[item], last = label, q


def batch(histories, model):
    return np.fromiter((p for seq in histories.values() for p in group_rows(seq,model)),float)


@cache
def _bundle():
    return joblib.load(MODEL)


def predict(history,target):
    main, model, weight = _bundle()
    base = main.probability(history,target)
    adjusted = deque(group_rows(history,model,target_question(target)),maxlen=1)[0]
    return float(base + weight*(adjusted-base))


def main():
    train = read_course_splits(DEFAULT_DATA_PATH,TRAIN_SHEET)[TRAIN_SHEET].histories
    years = training_years()
    ids = sorted(train)
    Random(436).shuffle(ids)
    held = set(ids[:len(ids)//3])
    learn = {s:h for s,h in train.items() if s not in held}
    tune = {s:h for s,h in train.items() if s in held}
    base = MasteryModel.fit(learn)
    p, truth = base.score_histories(tune)
    new = batch(tune,fit_groups(learn,years,base.states))
    results = {w:scores(truth,p+w*(new-p)) for w in (.2,.4,.6,.8,1.)}
    weight = max(results,key=lambda w:(results[w]["correct"],results[w]["auc"]))
    base = MasteryModel.load()
    model = fit_groups(train,years,base.states)
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump((base,model,weight),MODEL,compress=3)
    _bundle.cache_clear()
    val = read_course_splits(DEFAULT_DATA_PATH,VALIDATION_SHEET)[VALIDATION_SHEET].histories
    assert train.keys().isdisjoint(val)
    _,common,_,y = audit(val)
    old, truth_v = base.score_histories(val)
    np.testing.assert_array_equal(truth_v,y)
    output = old+weight*(batch(val,model)-old)
    right = (output >= .5) == y
    old_right = (old >= .5) == y
    offset, sizes, changes = 0, [], []
    for seq in val.values():
        n = len(seq)-1
        if n<1:
            continue
        for i in {1,max(1,n//2),n}:
            np.testing.assert_allclose(predict(seq[:i],target_question(seq[i])),output[offset+i-1],rtol=0,atol=1e-9)
        changes.append(int(right[offset:offset+n].sum()-old_right[offset:offset+n].sum()))
        sizes.append(n)
        offset += n
    draws = np.random.default_rng(42).integers(len(sizes),size=(3000,len(sizes)))
    shifts = np.array(changes)[draws].sum(axis=1)/np.array(sizes)[draws].sum(axis=1)
    report = dict(holdout_students=len(held), holdout_baseline=scores(truth,p), holdout_candidates=results,
                  weight=weight, validation_targets=len(y), threshold=.5, baseline=scores(y,old),
                  candidate=scores(y,output), common_fixed=int((common & right).sum()),
                  corrected=int((right & ~old_right).sum()), introduced=int((~right & old_right).sum()),
                  paired_student_bootstrap_interval=np.quantile(shifts,[.025,.975]).tolist())
    REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
