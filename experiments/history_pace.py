"""Evaluate the assignment's optional historical time fields, strictly after each answer."""

from collections import defaultdict, deque
from datetime import datetime
from functools import cache
import json
from math import log1p
from random import Random

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import catboost_accuracy as cat
from experiments import retry_accuracy as retry
from experiments.common_errors import audit
from experiments.profile_accuracy import scores
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, _timestamp, read_course_splits
from src.mastery_model import MasteryModel
from src.prediction_examples import target_question

MODEL = cat.DIRECTORY / "history-pace.joblib"
REPORT = cat.ROOT / "reports" / "history_pace.json"


def timestamp(record, key):
    value = record.get(key)
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.utcoffset() is not None else None
    try:
        return _timestamp(value)
    except (TypeError, ValueError):
        return None


def duration(start, end):
    if start is None or end is None:
        return None
    seconds = (end-start).total_seconds()
    return log1p(min(seconds,3600)) if seconds >= 0 else None


def clock_keys(item, previous_end):
    return ((item,previous_end.year), (item,previous_end.year,previous_end.month))


def statistics(histories):
    rates = defaultdict(lambda: [0,0])
    durations = defaultdict(lambda: [0.,0])
    for seq in histories.values():
        prev = None
        for a in seq:
            q = a["item_id"]
            if prev is not None:
                for key in clock_keys(q,prev):
                    rates[key][0] += a["correct"]
                    rates[key][1] += 1
            end = timestamp(a,"end_time")
            elapsed = duration(timestamp(a,"start_time"),end)
            if elapsed is not None:
                durations[q][0] += elapsed
                durations[q][1] += 1
            prev = end
    return retry.counts(histories), dict(rates), dict(durations)


def pace_rows(seq, stats, target=None):
    tally, rates, durations = stats
    past = first = None
    last_duration = last_gap = np.nan
    residual_time = recent_time = recent_gap = quick = 0.
    session_n = session_residual = 0
    timed_n = 0
    fast_hits, fast_count = 0,0
    for t, a in enumerate(seq if target is None else [*seq,target]):
        q = a["item_id"]
        hits,n = tally.get((q,),tally[()])
        expected = (hits+1)/(n+2)
        prior = expected
        calendar_rates = []
        if past is not None:
            for key in clock_keys(q,past):
                h,k = rates.get(key,(0,0))
                prior = (h+24*prior)/(k+24)
                calendar_rates.append(prior)
        else:
            calendar_rates = [expected,expected]
        if t or t==len(seq):
            yield [*calendar_rates, past.year if past else np.nan, past.month if past else np.nan,
                   past.weekday() if past else np.nan, past.hour if past else np.nan,
                   log1p(max(0,(past-first).days)) if past and first else np.nan,
                   last_duration,last_gap,recent_time,recent_gap,quick,residual_time/(timed_n+5),
                   log1p(session_n),session_residual/(session_n+4),fast_hits/(fast_count+4)]
        if t==len(seq):
            return
        # Every timestamp below belongs to an answer now revealed to the learner model.
        end = timestamp(a,"end_time")
        elapsed = duration(timestamp(a,"start_time"),end)
        if elapsed is not None:
            total,count = durations.get(q,(0,0))
            relative = elapsed - (total+5*3.5)/(count+5)
            residual_time += relative
            recent_time = .8*recent_time+.2*relative
            quick = .8*quick+.2*(elapsed<log1p(10))
            timed_n += 1
            if elapsed<log1p(10):
                fast_count += 1
                fast_hits += a["correct"]-expected
        gap = (end-past).total_seconds() if end and past else None
        last_gap = log1p(min(gap,7*86400)) if gap is not None and gap>=0 else np.nan
        if np.isfinite(last_gap):
            recent_gap = .8*recent_gap+.2*last_gap
        if gap is None or gap<0 or gap>1800:
            session_n = session_residual = 0
        session_n += 1
        session_residual += a["correct"]-expected
        last_duration = elapsed if elapsed is not None else np.nan
        if end is not None and first is None:
            first = end
        past = end


def rows(seq,stats,target=None):
    for original, pace in zip(cat.student_rows(seq,stats[0],target),pace_rows(seq,stats,target),strict=True):
        n = len(cat.CATEGORIES)
        yield original[:-n]+pace+original[-n:]


def matrix(histories,stats):
    records = [row for seq in histories.values() for row in rows(seq,stats)]
    labels = [a["correct"] for seq in histories.values() for a in seq[1:]]
    return cat.frame(records),np.array(labels)


def training_matrix(histories):
    keys = sorted(histories)
    Random(71).shuffle(keys)
    xs, ys = [], []
    for fold in range(5):
        held = set(keys[fold::5])
        stats = statistics({s:h for s,h in histories.items() if s not in held})
        x,y = matrix({s:h for s,h in histories.items() if s in held},stats)
        xs.append(x)
        ys.append(y)
    return pd.concat(xs,ignore_index=True),np.concatenate(ys),statistics(histories)


@cache
def _bundle():
    return joblib.load(MODEL), MasteryModel.load()


def predict(history,target):
    (net,stats,weight),baseline = _bundle()
    target = target_question(target)
    p = baseline.probability(history,target)
    if not any(timestamp(a,"end_time") is not None for a in history):
        return p
    return adjust_probability(history, target, p, (net, stats, weight))


def adjust_probability(history, target, p, bundle):
    net, stats, weight = bundle
    row = deque(rows(history,stats,target),maxlen=1)[0]
    value = net.predict_proba(cat.frame([row]),thread_count=1)[0,1]
    return float(p+weight*(value-p))


def main():
    train = read_course_splits(DEFAULT_DATA_PATH,TRAIN_SHEET,include_history_times=True)[TRAIN_SHEET].histories
    if any(timestamp(a,"end_time") is None for h in train.values() for a in h):
        raise ValueError("Expected a valid timestamp for every completed training answer")
    keys = sorted(train)
    Random(653).shuffle(keys)
    held = set(keys[:len(keys)//3])
    learn = {s:h for s,h in train.items() if s not in held}
    tune = {s:h for s,h in train.items() if s in held}
    p,y = MasteryModel.fit(learn).score_histories(tune)
    x,yt,stats = training_matrix(learn)
    xt,check = matrix(tune,stats)
    np.testing.assert_array_equal(y,check)
    options = []
    for depth in (5,8):
        net = cat.classifier(depth,750).fit(x,yt)
        for trees in (300,750):
            est = net.predict_proba(xt,ntree_end=trees,thread_count=4)[:,1]
            for weight in (.4,.7,1.):
                options.append(dict(depth=depth,trees=trees,weight=weight,**scores(y,p+weight*(est-p))))
    chosen = max(options,key=lambda c:(c["correct"],c["auc"]))
    print("Frozen historical-time model:",chosen,flush=True)
    x,yt,stats = training_matrix(train)
    weight = chosen["weight"]
    net = cat.classifier(chosen["depth"],chosen["trees"]).fit(x,yt)
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump((net,stats,weight),MODEL,compress=3)
    _bundle.cache_clear()
    val = read_course_splits(DEFAULT_DATA_PATH,VALIDATION_SHEET,include_history_times=True)[VALIDATION_SHEET].histories
    assert train.keys().isdisjoint(val)
    _,common,_,truth = audit(val)
    old,check = MasteryModel.load().score_histories(val)
    np.testing.assert_array_equal(truth,check)
    xv,yv = matrix(val,stats)
    np.testing.assert_array_equal(truth,yv)
    out = old+weight*(net.predict_proba(xv,thread_count=4)[:,1]-old)
    right, previous = (out>=.5)==truth, (old>=.5)==truth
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
    result = dict(holdout_students=len(held),holdout_baseline=scores(y,p),holdout_options=options,
                  chosen=chosen,threshold=.5,validation_targets=len(truth),three_field_baseline=scores(truth,old),
                  with_past_times=scores(truth,out),common_total=int(common.sum()),common_fixed=int((right&common).sum()),
                  corrected=int((right&~previous).sum()),introduced=int((~right&previous).sum()),
                  paired_student_bootstrap_interval=np.quantile(shifts,[.025,.975]).tolist())
    REPORT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="holdout_options"},indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
