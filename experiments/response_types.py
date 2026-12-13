"""A mixture of item-response models with shared ability and type-specific item difficulty."""

from collections import Counter, deque
from functools import cache
import json
from random import Random

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, softmax
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from experiments import catboost_accuracy as cat
from experiments import item_response as irt
from experiments.common_errors import audit
from experiments.profile_accuracy import scores
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.mastery_model import MasteryModel
from src.prediction_examples import target_question

MODEL = cat.DIRECTORY / "response-types.joblib"
REPORT = cat.ROOT / "reports" / "response_types.json"
ORDER_WEIGHT = .15


def observations(histories, index):
    size = len(index)+1
    seen = np.zeros((len(histories), size))
    hits = np.zeros_like(seen)
    routes = []
    frequency = Counter()
    for row, seq in enumerate(histories.values()):
        items = [index[a["item_id"]] for a in seq]
        np.add.at(seen[row], items, 1)
        np.add.at(hits[row], items, [a["correct"] for a in seq])
        route = Counter(zip([-1, *items[:-1]], items))
        routes.append(route)
        frequency.update(route)
    pairs = {pair:i for i,pair in enumerate(sorted(p for p,n in frequency.items() if n>=5))}
    rows, columns, values = [], [], []
    for i, route in enumerate(routes):
        for pair,count in route.items():
            if pair in pairs:
                rows.append(i)
                columns.append(pairs[pair])
                values.append(count)
    path_counts = csr_matrix((values,(rows,columns)),shape=(len(routes),len(pairs)))
    return seen, hits, pairs, path_counts


def fit(histories, anchor, groups):
    index, intercept, loading, mean, covariance = anchor
    seen, hits, pairs, paths = observations(histories,index)
    n, m = seen.shape
    nodes, weights = np.polynomial.hermite.hermgauss(9)
    ability = mean[0] + np.sqrt(2*covariance[0,0])*nodes
    ability_prior = weights/weights.sum()
    base = intercept + ability[:,None]*loading[:,0]
    # Initialize from question-level residuals, then fit all groups jointly by EM.
    rate = expit(intercept)
    residuals = (hits-seen*rate) / np.sqrt(.4+seen*rate*(1-rate))
    membership = KMeans(n_clusters=groups,n_init=4,random_state=29).fit_predict(residuals)
    soft = .9*np.eye(groups)[membership] + .1/groups
    resp = soft[:,:,None]*ability_prior
    delta = np.zeros((groups,m))
    predecessor = np.array([key[0]+1 for key in pairs])
    total = np.asarray(paths.sum(axis=0)).ravel()
    pooled = total / np.bincount(predecessor,weights=total)[predecessor]
    for _ in range(32):
        soft = resp.sum(axis=2)
        group_prior = (soft.sum(axis=0)+2)/(n+2*groups)
        support = (resp.reshape(n,-1).T @ seen).reshape(groups,len(nodes),m)
        success = (soft.T @ hits)
        for _ in range(5):
            prob = expit(base[None,:,:]+delta[:,None,:])
            grad = (support*prob).sum(axis=1)-success+5*delta
            curvature = (support*prob*(1-prob)).sum(axis=1)+5
            delta -= np.clip(grad/curvature,-1,1)
        local = np.asarray(paths.T @ soft).T
        denominators = np.stack([np.bincount(predecessor,weights=v)[predecessor] for v in local])
        route_log_ratio = np.log((local+30*pooled)/(denominators+30)/pooled)
        logits = base[None,:,:]+delta[:,None,:]
        loglike = hits @ logits.reshape(-1,m).T - seen @ np.logaddexp(0,logits).reshape(-1,m).T
        logprior = np.log(group_prior[:,None]*ability_prior)
        loglike = loglike.reshape(n,groups,len(nodes)) + logprior + ORDER_WEIGHT*(paths @ route_log_ratio.T)[:,:,None]
        resp = softmax(loglike.reshape(n,-1),axis=1).reshape(n,groups,len(nodes))
    return dict(index=index, pairs=pairs, log_ratios=route_log_ratio.T,
                rates=expit(logits).transpose(2,0,1), prior=group_prior[:,None]*ability_prior)


def rows(seq, model, target=None):
    prior = model["prior"]
    posterior = prior.copy()
    last = -1
    index = model["index"]
    for t, a in enumerate(seq if target is None else [*seq,target]):
        item = index.get(a["item_id"],len(index))
        pair = model["pairs"].get((last,item))
        if pair is not None:
            posterior *= np.exp(ORDER_WEIGHT*model["log_ratios"][pair])[:,None]
            posterior /= posterior.sum()
        rates = model["rates"][item]
        if t or t==len(seq):
            yield np.sum(posterior*rates)
        if t==len(seq):
            return
        posterior *= rates if a["correct"] else 1-rates
        posterior /= posterior.sum()
        # Allow the effective learner profile to change as the course progresses.
        posterior = .993*posterior+.007*prior
        last = item


def batch(histories, model):
    return np.fromiter((p for seq in histories.values() for p in rows(seq,model)),float)


@cache
def _bundle():
    return joblib.load(MODEL), MasteryModel.load()


def predict(history,target):
    (model,weight), baseline = _bundle()
    p = baseline.probability(history,target)
    estimate = deque(rows(history,model,target_question(target)),maxlen=1)[0]
    return float(p+weight*(estimate-p))


def main():
    train = read_course_splits(DEFAULT_DATA_PATH,TRAIN_SHEET)[TRAIN_SHEET].histories
    ids = sorted(train)
    Random(653).shuffle(ids)
    held = set(ids[:len(ids)//3])
    learn = {s:h for s,h in train.items() if s not in held}
    tune = {s:h for s,h in train.items() if s in held}
    p,y = MasteryModel.fit(learn).score_histories(tune)
    anchor = irt.fit(learn,1)
    candidates = []
    for groups in (4,10,20):
        estimate = batch(tune,fit(learn,anchor,groups))
        for weight in (.2,.4,.6,.8,1.):
            candidates.append(dict(groups=groups,weight=weight,**scores(y,p+weight*(estimate-p))))
    chosen = max(candidates,key=lambda c:(c["correct"],c["auc"]))
    model = fit(train,irt.fit(train,1),chosen["groups"])
    weight = chosen["weight"]
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump((model,weight),MODEL,compress=3)
    _bundle.cache_clear()
    val = read_course_splits(DEFAULT_DATA_PATH,VALIDATION_SHEET)[VALIDATION_SHEET].histories
    assert train.keys().isdisjoint(val)
    _,common,_,truth = audit(val)
    old,check = MasteryModel.load().score_histories(val)
    np.testing.assert_array_equal(truth,check)
    standalone = batch(val,model)
    out = old+weight*(standalone-old)
    right, previous = (out>=.5)==truth, (old>=.5)==truth
    sizes, gains, offset = [], [], 0
    for seq in val.values():
        n = len(seq)-1
        if n<=0:
            continue
        for i in {1,max(1,n//2),n}:
            np.testing.assert_allclose(predict(seq[:i],seq[i]),out[offset+i-1],atol=1e-10,rtol=0)
        sizes.append(n)
        gains.append(int(right[offset:offset+n].sum()-previous[offset:offset+n].sum()))
        offset += n
    draws = np.random.default_rng(42).integers(len(sizes),size=(3000,len(sizes)))
    shifts = np.asarray(gains)[draws].sum(axis=1)/np.asarray(sizes)[draws].sum(axis=1)
    result = dict(holdout_students=len(held),holdout_baseline=scores(y,p),holdout_options=candidates,
                  chosen=chosen,validation_targets=len(truth),threshold=.5,baseline=scores(truth,old),
                  types_only=scores(truth,standalone),candidate=scores(truth,out),
                  common_total=int(common.sum()),common_fixed=int((right&common).sum()),
                  corrected=int((right&~previous).sum()),introduced=int((~right&previous).sum()),
                  paired_student_bootstrap_interval=np.quantile(shifts,[.025,.975]).tolist())
    REPORT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "holdout_options"},indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
