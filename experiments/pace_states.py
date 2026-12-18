"""Filter mastery using response times revealed after each historical answer."""

from collections import deque
from functools import cache
import json
from random import Random

import joblib
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from experiments import history_pace as pace
from experiments import state_accuracy as state
from experiments.common_errors import audit
from experiments.profile_accuracy import scores
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.mastery_model import MasteryModel
from src.prediction_examples import target_question

MODEL = pace.cat.DIRECTORY / "pace-states.joblib"
REPORT = pace.cat.ROOT / "reports" / "pace_states.json"
TIME_EDGES = (-1.2, -.5, 0., .6, 1.3)
TIME_BINS = len(TIME_EDGES)+1


def time_bin(a, durations):
    elapsed = pace.duration(pace.timestamp(a,"start_time"),pace.timestamp(a,"end_time"))
    if elapsed is None:
        return TIME_BINS
    total,n = durations.get(a["item_id"],(0,0))
    relative = elapsed-(total+5*3.5)/(n+5)
    return int(np.searchsorted(TIME_EDGES,relative))


def fit(histories, mastery, durations):
    """Anchor 16 joint states to the existing mastery model and two persistent pace modes."""
    start = np.kron(mastery["start"],[.5,.5])
    trans = np.kron(mastery["transition"],[[.93,.07],[.07,.93]])
    anchor = np.repeat(mastery["emission"],2,axis=1)
    speed = np.tile([-1,1],len(mastery["start"]))
    rates = expit(logit(anchor)+.1*speed)
    seqs = []
    for h in histories.values():
        events = state.codes(h,mastery["index"])
        times = [time_bin(a,durations) for a in h]
        seqs.append(np.column_stack((events,times)))
    seqs.sort(key=len,reverse=True)
    tape = [np.array([s[t] for s in seqs if len(s)>t]) for t in range(len(seqs[0]))]
    keys,y,times = np.vstack(tape).T
    codes = (TIME_BINS+1)*y+times
    observed = times<TIME_BINS
    counts = np.bincount(times[observed],minlength=TIME_BINS)+1
    density = counts[:,None]*np.exp(np.linspace(-.8,.8,TIME_BINS)[:,None]*speed)
    density /= density.sum(axis=0)
    timing = np.tile(np.vstack((density,np.ones_like(start))),(2,1))
    for _ in range(16):
        filtered, likelihoods = [], []
        for obs in tape:
            q,label,bin_id = obs.T
            likelihood = np.where(label[:,None],rates[q],1-rates[q]) * timing[(TIME_BINS+1)*label+bin_id]**.65
            prior = filtered[-1][:len(obs)] @ trans if filtered else start
            posterior = prior*likelihood
            filtered.append(posterior/posterior.sum(axis=1,keepdims=True))
            likelihoods.append(likelihood)
        beta = np.ones_like(filtered[-1])
        for t in reversed(range(len(tape))):
            posterior = filtered[t]*beta
            filtered[t] = posterior/posterior.sum(axis=1,keepdims=True)
            if t:
                backward = (likelihoods[t]*beta) @ trans.T
                beta = np.ones_like(filtered[t-1])
                beta[:len(backward)] = backward/backward.max(axis=1,keepdims=True)
        weights = np.vstack(filtered)
        support = np.stack([np.bincount(keys,weights=w,minlength=len(anchor)) for w in weights.T],axis=1)
        hits = np.stack([np.bincount(keys,weights=w*y,minlength=len(anchor)) for w in weights.T],axis=1)
        rates = (hits+18*anchor)/(support+18)
        distribution = np.stack([np.bincount(codes,weights=w,minlength=2*(TIME_BINS+1)) for w in weights.T],axis=1)
        for label in (0,1):
            left = (TIME_BINS+1)*label
            part = distribution[left:left+TIME_BINS]+2
            timing[left:left+TIME_BINS] = part/part.sum(axis=0)
    return dict(start=start,trans=trans,rates=rates,timing=timing,index=mastery["index"],durations=durations)


def rows(seq,model,target=None):
    pi = model["start"]
    prev = {}
    for t,a in enumerate(seq if target is None else [*seq,target]):
        q = a["item_id"]
        idx = model["index"].get(q,len(model["index"]))
        rate = model["rates"][3*idx+prev.get(q,-1)+1]
        if t or t==len(seq):
            yield pi@rate
        if t==len(seq):
            return
        y = a["correct"]
        evidence = model["timing"][(TIME_BINS+1)*y+time_bin(a,model["durations"])]**.65
        post = pi*(rate if y else 1-rate)*evidence
        pi = (post/post.sum())@model["trans"]
        prev[q] = y


def batch(histories,model):
    return np.fromiter((p for seq in histories.values() for p in rows(seq,model)),float)


@cache
def _bundle():
    return joblib.load(MODEL)


def predict(history,target):
    p = pace.predict(history,target)
    if not any(pace.timestamp(a,"end_time") is not None for a in history):
        return p
    model,weight = _bundle()
    value = deque(rows(history,model,target_question(target)),maxlen=1)[0]
    return float(p+weight*(value-p))


def main():
    train = read_course_splits(DEFAULT_DATA_PATH,TRAIN_SHEET,include_history_times=True)[TRAIN_SHEET].histories
    ids = sorted(train)
    Random(653).shuffle(ids)
    held = set(ids[:len(ids)//3])
    learn = {s:h for s,h in train.items() if s not in held}
    tune = {s:h for s,h in train.items() if s in held}
    base = MasteryModel.fit(learn)
    p,y = base.score_histories(tune)
    recipe = json.loads(pace.REPORT.read_text())["chosen"]
    x, yt, stats = pace.training_matrix(learn)
    tree = pace.cat.classifier(recipe["depth"],recipe["trees"]).fit(x,yt)
    xt, check = pace.matrix(tune,stats)
    np.testing.assert_array_equal(y,check)
    timed = p+recipe["weight"]*(tree.predict_proba(xt,thread_count=4)[:,1]-p)
    est = batch(tune,fit(learn,base.states,stats[2]))
    options = {w:scores(y,timed+w*(est-timed)) for w in (.2,.4,.6,1.)}
    weight = max(options,key=lambda w:(options[w]["correct"],options[w]["auc"]))
    (tree,stats,first_weight), base = pace._bundle()
    model = fit(train,base.states,stats[2])
    joblib.dump((model,weight),MODEL,compress=3)
    _bundle.cache_clear()
    val = read_course_splits(DEFAULT_DATA_PATH,VALIDATION_SHEET,include_history_times=True)[VALIDATION_SHEET].histories
    assert train.keys().isdisjoint(val)
    _,common,_,truth = audit(val)
    old,check = base.score_histories(val)
    np.testing.assert_array_equal(truth,check)
    xv,yv = pace.matrix(val,stats)
    np.testing.assert_array_equal(truth,yv)
    first = old+first_weight*(tree.predict_proba(xv,thread_count=4)[:,1]-old)
    out = first+weight*(batch(val,model)-first)
    right,previous = (out>=.5)==truth,(old>=.5)==truth
    sizes, gains, offset = [], [], 0
    for seq in val.values():
        n = len(seq)-1
        if n<=0:
            continue
        for i in {1,max(1,n//2),n}:
            np.testing.assert_allclose(predict(seq[:i],target_question(seq[i])),out[offset+i-1],atol=1e-10,rtol=0)
        sizes.append(n)
        gains.append(int(right[offset:offset+n].sum()-previous[offset:offset+n].sum()))
        offset += n
    draws = np.random.default_rng(42).integers(len(sizes),size=(3000,len(sizes)))
    shifts = np.asarray(gains)[draws].sum(axis=1)/np.asarray(sizes)[draws].sum(axis=1)
    result = dict(holdout_students=len(held),holdout_time_tree=scores(y,timed),holdout_options=options,
                  weight=weight,threshold=.5,validation_targets=len(truth),three_field_baseline=scores(truth,old),
                  time_tree=scores(truth,first),with_past_times=scores(truth,out),common_fixed=int((right&common).sum()),
                  corrected=int((right&~previous).sum()),introduced=int((~right&previous).sum()),
                  paired_student_bootstrap_interval=np.quantile(shifts,[.025,.975]).tolist())
    REPORT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
