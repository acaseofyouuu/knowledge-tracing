"""Calibrate item-response predictions using past model errors on disjoint students."""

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
from experiments import item_response as irt
from experiments.common_errors import audit
from experiments.profile_accuracy import scores
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.mastery_model import MasteryModel
from src.prediction_examples import target_question

MODEL = cat.DIRECTORY / "history-calibration.joblib"
REPORT = cat.ROOT / "reports" / "history_calibration.json"


def base_probabilities(histories, baseline, ability):
    p, y = baseline.score_histories(histories)
    return p, irt.batch(histories, ability, .025), y


def calibration_rows(seq, p, a):
    sums, counts = np.zeros(4), np.zeros(4)
    for i, (base, ability) in enumerate(zip(p, a, strict=True)):
        score = logit(base)
        difference = logit(ability)-score
        past = 4*sums/(counts+8)
        yield [1,score,difference,difference*(base-.5),*past,
               *list(past*(base-.5)),min(i/100,2)*difference]
        # Previous prediction errors begin after each student's unscored first answer.
        if i+1 < len(seq) and "correct" in seq[i+1]:
            residual = seq[i+1]["correct"] - (.75*base+.25*ability)
            sums[-1] *= .90
            counts[-1] *= .90
            band = 0 if base < .4 else 1 if base < .7 else 2
            sums[[band,3]] += residual
            counts[[band,3]] += 1


def design(histories, baseline, ability, vocab):
    p, a, y = base_probabilities(histories, baseline, ability)
    rows, items, offset = [], [], 0
    for seq in histories.values():
        n = max(0,len(seq)-1)
        rows.extend(calibration_rows(seq,p[offset:offset+n],a[offset:offset+n]))
        items.extend(vocab.get(record["item_id"],len(vocab)) for record in seq[1:])
        offset += n
    return np.asarray(rows), np.array(items), p, y


def fit_calibrator(x, q, p, y, m, shrinkage):
    # Start from the default log odds. Shrink per-item adjustments toward zero.
    d = x.shape[1]
    offset = logit(p)
    regularizer = np.r_[np.full(d,10.),np.full(m,shrinkage)]
    def objective(theta):
        logits = offset+x@theta[:d]+theta[d:][q]
        err = expit(logits)-y
        loss = (np.logaddexp(0,logits)-y*logits).sum()+.5*np.dot(regularizer*theta,theta)
        grad = np.r_[x.T@err,np.bincount(q,err,minlength=m)]+regularizer*theta
        return loss,grad
    result = minimize(objective,np.zeros(d+m),jac=True,method="L-BFGS-B",options={"maxiter":160})
    return result.x[:d],result.x[d:]


def apply_calibration(x,q,p,params):
    coefficients,item_bias = params
    return expit(logit(p)+x@coefficients+item_bias[q])


@cache
def _bundle():
    return joblib.load(MODEL)


def predict(history,target):
    base,ability,vocab,params=_bundle()
    target=target_question(target)
    p=base.probability(history,target)
    a=deque(irt.rows(history,ability,.025,target),maxlen=1)[0]
    if len(history)>1:
        past_base,past_ability,_=base_probabilities({0:history},base,ability)
        ps,estimates=np.r_[past_base,p],np.r_[past_ability,a]
    else:
        ps,estimates=[p],[a]
    row=deque(calibration_rows(history,ps,estimates),maxlen=1)[0]
    q=vocab.get(target["item_id"],len(vocab))
    return float(apply_calibration(np.asarray(row),q,p,params))


def main():
    train=read_course_splits(DEFAULT_DATA_PATH,TRAIN_SHEET)[TRAIN_SHEET].histories
    keys=sorted(train)
    Random(893).shuffle(keys)
    vocab={q:i for i,q in enumerate(sorted({a["item_id"] for h in train.values() for a in h}))}
    parts=[]
    for fold in range(3):
        held=set(keys[fold::3])
        learn={s:h for s,h in train.items() if s not in held}
        tune={s:h for s,h in train.items() if s in held}
        parts.append(design(tune,MasteryModel.fit(learn),irt.fit(learn,8),vocab))
        print("Completed calibration fold",fold+1,flush=True)
    stack=lambda blocks: tuple(np.concatenate(group) for group in zip(*blocks,strict=True))
    x,q,p,y=stack(parts)
    candidates={}
    for reg in (20,100,1000):
        pred=[]
        for j, (xt,qt,pt,_) in enumerate(parts):
            fitted=fit_calibrator(*stack([v for i,v in enumerate(parts) if i!=j]),len(vocab)+1,reg)
            pred.append(apply_calibration(xt,qt,pt,fitted))
        candidates[reg]=scores(y,np.concatenate(pred))
    best=max(candidates,key=lambda k:(candidates[k]["correct"],candidates[k]["auc"]))
    params=fit_calibrator(x,q,p,y,len(vocab)+1,best)
    base,ability=MasteryModel.load(),irt.fit(train,8)
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump((base,ability,vocab,params),MODEL,compress=3)
    _bundle.cache_clear()
    val=read_course_splits(DEFAULT_DATA_PATH,VALIDATION_SHEET)[VALIDATION_SHEET].histories
    assert train.keys().isdisjoint(val)
    _,common,_,truth=audit(val)
    xv,qv,old,yv=design(val,base,ability,vocab)
    np.testing.assert_array_equal(truth,yv)
    out=apply_calibration(xv,qv,old,params)
    right,previous=(out>=.5)==truth,(old>=.5)==truth
    sizes,delta,offset=[],[],0
    for seq in val.values():
        n=len(seq)-1
        if n<1:
            continue
        for i in {1,max(1,n//2),n}:
            np.testing.assert_allclose(predict(seq[:i],seq[i]),out[offset+i-1],rtol=0,atol=1e-9)
        sizes.append(n)
        delta.append(int(right[offset:offset+n].sum()-previous[offset:offset+n].sum()))
        offset+=n
    samples=np.random.default_rng(42).integers(len(sizes),size=(3000,len(sizes)))
    shifts=np.array(delta)[samples].sum(axis=1)/np.array(sizes)[samples].sum(axis=1)
    report=dict(oof_students=len(train),oof_baseline=scores(y,p),oof_candidates=candidates,shrinkage=best,
                threshold=.5,validation_targets=len(truth),baseline=scores(truth,old),candidate=scores(truth,out),
                common_fixed=int((common&right).sum()),corrected=int((right&~previous).sum()),
                introduced=int((~right&previous).sum()),paired_student_bootstrap_interval=np.quantile(shifts,[.025,.975]).tolist())
    REPORT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
