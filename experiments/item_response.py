"""Estimate multidimensional item difficulty/discrimination and update ability from past answers."""

from collections import deque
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

MODEL = cat.DIRECTORY / "online-item-response.joblib"
REPORT = cat.ROOT / "reports" / "item_response.json"


def fit(histories, rank):
    keys = sorted({a["item_id"] for seq in histories.values() for a in seq})
    index = {q:i for i,q in enumerate(keys)}
    n,m = len(histories),len(keys)
    seen, hits = np.zeros((n,m)), np.zeros((n,m))
    for i,seq in enumerate(histories.values()):
        q = [index[a["item_id"]] for a in seq]
        np.add.at(seen[i],q,1)
        np.add.at(hits[i],q,[a["correct"] for a in seq])
    overall = hits.sum()/seen.sum()
    prior = logit((hits.sum(axis=0)+6*overall)/(seen.sum(axis=0)+6))
    def unpack(theta):
        return theta[:m],theta[m:m+n*rank].reshape(n,rank),theta[m+n*rank:].reshape(m,rank)
    def objective(theta):
        bias, ability, loading = unpack(theta)
        logits = bias + ability @ loading.T
        err = seen*expit(logits)-hits
        loss = np.sum(seen*np.logaddexp(0,logits)-hits*logits)
        loss += .5*np.sum((bias-prior)**2)+.5*np.sum(ability**2)+6*np.sum(loading**2)
        grad = np.r_[err.sum(axis=0)+bias-prior,(err@loading+ability).ravel(),
                     (err.T@ability+12*loading).ravel()]
        return loss, grad
    initial = np.r_[prior,np.random.default_rng(405).normal(0,.1,(n+m)*rank)]
    result = minimize(objective,initial,jac=True,method="L-BFGS-B",options={"maxiter":150,"ftol":1e-9})
    bias, ability, loading = unpack(result.x)
    # Account for posterior uncertainty in the initial ability variance of a new student.
    prob = expit(bias + ability@loading.T)
    information = np.einsum("ni,ir,is->nrs",seen*prob*(1-prob),loading,loading,optimize=True)
    cov = np.atleast_2d(np.cov(ability.T)) + np.linalg.inv(np.eye(rank)+information).mean(axis=0)
    return index,np.r_[bias,logit(overall)],np.vstack((loading,np.zeros(rank))),ability.mean(axis=0),cov


def rows(seq,model,drift,target=None):
    index,bias,loading,initial,cov = model
    mean = initial.copy()
    variance = cov.copy()
    for t,a in enumerate(seq if target is None else [*seq,target]):
        q = index.get(a["item_id"],len(index))
        h = loading[q]
        log_odds = bias[q]+mean@h
        v = variance@h
        spread = max(0.,v@h)
        p = expit(log_odds/np.sqrt(1+np.pi*spread/8))
        if t or t==len(seq):
            yield p
        if t==len(seq):
            return
        local = expit(log_odds)
        slope = local*(1-local)
        gain = v/(1+slope*spread)
        mean += gain*(a["correct"]-local)
        variance -= np.outer(gain,v)*slope
        variance = (1-drift)*variance + drift*cov


def batch(histories,model,drift):
    return np.fromiter((p for seq in histories.values() for p in rows(seq,model,drift)),float)


@cache
def _bundle():
    return joblib.load(MODEL)


def predict(history,target):
    base, model, (rank, drift, weight) = _bundle()
    p = base.probability(history,target)
    estimate = deque(rows(history,model,drift,target_question(target)),maxlen=1)[0]
    return float(p+weight*(estimate-p))


def main():
    train = read_course_splits(DEFAULT_DATA_PATH, TRAIN_SHEET)[TRAIN_SHEET].histories
    ids = sorted(train)
    Random(436).shuffle(ids)
    results = {}
    truths, baselines = [], []
    for part in (0,1):
        held = set(ids[part::3])
        learn = {s:h for s,h in train.items() if s not in held}
        tune = {s:h for s,h in train.items() if s in held}
        p,y = MasteryModel.fit(learn).score_histories(tune)
        truths.append(y)
        baselines.append(p)
        for rank in (1,4,8):
            model = fit(learn,rank)
            for drift in (0.,.025):
                estimate = batch(tune,model,drift)
                for weight in (.25,.5,.75,1.):
                    results.setdefault((rank,drift,weight),[]).append(p+weight*(estimate-p))
        print("Completed training holdout",part+1,flush=True)
    y = np.concatenate(truths)
    metrics = {k:scores(y,np.concatenate(v)) for k,v in results.items()}
    chosen = max(metrics,key=lambda k:(metrics[k]["correct"],metrics[k]["auc"]))
    rank,drift,weight = chosen
    model = fit(train,rank)
    base = MasteryModel.load()
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump((base,model,chosen),MODEL,compress=3)
    _bundle.cache_clear()
    val = read_course_splits(DEFAULT_DATA_PATH, VALIDATION_SHEET)[VALIDATION_SHEET].histories
    assert train.keys().isdisjoint(val)
    _,common,_,truth = audit(val)
    old,check = base.score_histories(val)
    np.testing.assert_array_equal(truth,check)
    out = old+weight*(batch(val,model,drift)-old)
    right, previous = (out>=.5)==truth, (old>=.5)==truth
    offset, sizes, differences = 0, [], []
    for seq in val.values():
        n=len(seq)-1
        if n<1:
            continue
        for i in {1,max(1,n//2),n}:
            np.testing.assert_allclose(predict(seq[:i],target_question(seq[i])),out[offset+i-1],rtol=0,atol=1e-9)
        sizes.append(n)
        differences.append(int(right[offset:offset+n].sum()-previous[offset:offset+n].sum()))
        offset+=n
    draws=np.random.default_rng(42).integers(len(sizes),size=(3000,len(sizes)))
    shifts=np.array(differences)[draws].sum(axis=1)/np.array(sizes)[draws].sum(axis=1)
    report=dict(holdout_students=len(ids[0::3])+len(ids[1::3]),holdout_baseline=scores(y,np.concatenate(baselines)),
                holdout_candidate=metrics[chosen],rank=rank,drift=drift,weight=weight,
                threshold=.5,validation_targets=len(truth),baseline=scores(truth,old),candidate=scores(truth,out),
                common_fixed=int((common&right).sum()),corrected=int((right&~previous).sum()),
                introduced=int((~right&previous).sum()),paired_student_bootstrap_interval=np.quantile(shifts,[.025,.975]).tolist())
    REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
