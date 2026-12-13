"""A small attention model over earlier item/outcome pairs, evaluated by student."""

from collections import Counter
from functools import cache
import json
from random import Random

import numpy as np
from scipy.special import logit
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from experiments import catboost_accuracy as cat
from experiments.common_errors import audit
from experiments.profile_accuracy import scores
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.mastery_model import MasteryModel
from src.prediction_examples import target_question

STRIDE = 64
LENGTH = 2 * STRIDE
WIDTH = 24
HEADS = 3
CHECKPOINTS = (3, 6, 12, 20)
MODEL = cat.DIRECTORY / "question-attention.pt"
REPORT = cat.ROOT / "reports" / "question_attention.json"


def schema(histories):
    seen, hits, skills = Counter(), Counter(), set()
    for seq in histories.values():
        for a in seq:
            q = a["item_id"]
            seen[q] += 1
            hits[q] += a["correct"]
            skills.update(a["kc_ids"])
    return dict(items={q: i+1 for i, q in enumerate(sorted(seen))},
                skills={k: i+1 for i, k in enumerate(sorted(skills))},
                n=dict(seen), hits=dict(hits))


def encode(seq, spec, exclude_student=False):
    """Only an observed answer updates history features; the final query may lack a label."""
    n, hits = spec["n"], spec["hits"]
    exclude_n, exclude_hits = Counter(), Counter()
    if exclude_student:
        for a in seq:
            exclude_n[a["item_id"]] += 1
            exclude_hits[a["item_id"]] += a["correct"]
    prior = (sum(hits.values())-sum(exclude_hits.values())+1) / (sum(n.values())-sum(exclude_n.values())+2)
    features, questions, labels, skills = [], [], [], []
    residual_sum, recent, last = 0., 0., None
    topic_sum, topic_n, seen = Counter(), Counter(), Counter()
    for t, a in enumerate(seq):
        q = a["item_id"]
        ks = sorted(set(a["kc_ids"]))
        rate = (hits.get(q, 0)-exclude_hits[q]+10*prior)/(n.get(q, 0)-exclude_n[q]+10)
        skill_history = sum(topic_sum[k] for k in ks)/(5+sum(topic_n[k] for k in ks))
        features.append([logit(rate), residual_sum/(t+5), recent, skill_history,
                         np.log1p(t)/5, np.log1p(seen[q]), float(last == q)])
        questions.append(spec["items"].get(q, 0))
        skills.append([spec["skills"].get(k, 0) for k in ks])
        labels.append(a.get("correct", -1))
        if "correct" in a:
            residual = a["correct"]-rate
            residual_sum += residual
            recent = .86*recent+.14*residual
            for k in ks:
                topic_sum[k] += residual
                topic_n[k] += 1
            seen[q] += 1
            last = q
    return questions, skills, features, labels


def dataset(histories, spec, training=False):
    seqs = [encode(h, spec, training) for h in histories.values() if h]
    windows = [(s, offset) for s in seqs for offset in range(0, len(s[0]), STRIDE)]
    kmax = max(1, max(len(ks) for s in seqs for ks in s[1]))
    shape = (len(windows), LENGTH)
    q = np.zeros(shape, dtype=np.int64)
    k = np.zeros((*shape, kmax), dtype=np.int64)
    x = np.zeros((*shape, 7), dtype=np.float32)
    y = np.zeros(shape, dtype=np.float32)
    scored = np.zeros(shape, dtype=bool)
    for row, ((qs, kcs, xs, ys), start) in enumerate(windows):
        left, end = max(0, start-STRIDE), min(start+STRIDE, len(qs))
        length = end-left
        q[row,:length], x[row,:length], y[row,:length] = qs[left:end], xs[left:end], ys[left:end]
        for t, ks in enumerate(kcs[left:end]):
            k[row, t, :len(ks)] = ks
        scored[row, max(1,start)-left:length] = True
    return tuple(torch.from_numpy(arr) for arr in (q,k,x,y,scored))


class QuestionAttention(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.item = nn.Embedding(len(spec["items"])+1, WIDTH, padding_idx=0)
        self.skill = nn.Embedding(len(spec["skills"])+1, WIDTH, padding_idx=0)
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH+2, WIDTH)
        self.value = nn.Linear(WIDTH*2+2, WIDTH)
        self.output = nn.Sequential(nn.Linear(2*WIDTH+7, 40), nn.SiLU(), nn.Dropout(.2), nn.Linear(40, 1))
        nn.init.normal_(self.output[-1].weight, std=.01)
        nn.init.zeros_(self.output[-1].bias)
        t = torch.arange(LENGTH)
        lag = t[:,None]-t[None,:]
        distance = lag.clamp_min(1).float().log()
        bias = -torch.tensor([0.,.55,1.5])[:,None,None]*distance
        bias.masked_fill_((lag<=0) | (lag>STRIDE), float("-inf"))
        # A neutral memory entry makes the first query well defined.
        self.register_buffer("attention_bias", F.pad(bias, (1,0), value=0.))

    def forward(self, q, skills, features, labels):
        n, length = q.shape
        embedding = self.item(q) + self.skill(skills).sum(-2)/(skills!=0).sum(-1,keepdim=True).clamp_min(1)
        answer = labels.clamp(0,1).unsqueeze(-1)
        residual = answer-features[:,:,:1].sigmoid()
        evidence = torch.cat((answer, residual), dim=-1)
        def heads(array):
            return array.reshape(n,length,HEADS,WIDTH//HEADS).transpose(1,2)
        query = heads(self.query(embedding))
        key = heads(self.key(torch.cat((embedding,evidence),dim=-1)))
        value = heads(self.value(torch.cat((embedding,embedding*(2*answer-1),evidence),dim=-1)))
        context = F.scaled_dot_product_attention(query, F.pad(key,(0,0,1,0)), F.pad(value,(0,0,1,0)),
                                                 attn_mask=self.attention_bias[:,:length,:length+1])
        context = context.transpose(1,2).reshape(n,length,WIDTH)
        correction = self.output(torch.cat((features,embedding,context),dim=-1)).squeeze(-1)
        return features[:,:,0]+correction


@torch.no_grad()
def probabilities(net, data):
    net.eval()
    chunks = []
    for start in range(0,len(data[0]),32):
        q,k,x,y,mask = (arr[start:start+32] for arr in data)
        chunks.append(net(q,k,x,y).sigmoid()[mask].numpy())
    return np.concatenate(chunks)


def train(spec, data, epochs, seed, evaluate=None):
    torch.manual_seed(seed)
    model = QuestionAttention(spec)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    for epoch in range(1,epochs+1):
        model.train()
        for idx in torch.randperm(len(data[0])).split(24):
            q,k,x,y,mask = (a[idx] for a in data)
            logits = model(q,k,x,y)
            if not mask.any():
                continue
            loss = F.binary_cross_entropy_with_logits(logits[mask],y[mask])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        if evaluate is not None and epoch in CHECKPOINTS:
            evaluate(epoch, model)
    return model.eval()


@cache
def _bundle():
    saved = torch.load(MODEL,map_location="cpu",weights_only=True)
    nets = []
    for state in saved["weights"]:
        net = QuestionAttention(saved["schema"])
        net.load_state_dict(state)
        nets.append(net.eval())
    return saved["schema"], nets, saved["blend"], MasteryModel.load()


@torch.no_grad()
def predict(history, target):
    spec,nets,blend,base = _bundle()
    seq = [*history,target_question(target)]
    data = dataset({0:seq},spec)
    # Evaluate just the chunk containing the target, including when history is empty.
    q,k,x,y = (arr[-1:] for arr in data[:4])
    local_t = len(seq)-1-max(0,(len(history)//STRIDE)*STRIDE-STRIDE)
    p = np.mean([net(q,k,x,y)[0,local_t].sigmoid().item() for net in nets])
    original = base.probability(history,target)
    return float(original+blend*(p-original))


def main():
    torch.set_num_threads(3)
    histories = read_course_splits(DEFAULT_DATA_PATH,TRAIN_SHEET)[TRAIN_SHEET].histories
    ids = sorted(histories)
    Random(653).shuffle(ids)
    hold_ids = set(ids[:len(ids)//3])
    fit = {s:h for s,h in histories.items() if s not in hold_ids}
    hold = {s:h for s,h in histories.items() if s in hold_ids}
    baseline,y = MasteryModel.fit(fit).score_histories(hold)
    spec = schema(fit)
    training, tuning = dataset(fit,spec,True), dataset(hold,spec)
    np.testing.assert_array_equal(y,tuning[3][tuning[4]].numpy())
    outputs = {epoch:[] for epoch in CHECKPOINTS}
    for seed in (7,31):
        train(spec,training,max(CHECKPOINTS),seed,lambda epoch,net: outputs[epoch].append(probabilities(net,tuning)))
        print("Finished training-only comparison for seed",seed,flush=True)
    options = []
    for epoch,probs in outputs.items():
        p = np.mean(probs,axis=0)
        for weight in (.25,.5,.75,1.):
            options.append(dict(epoch=epoch, weight=weight, **scores(y,baseline+weight*(p-baseline))))
    chosen = max(options,key=lambda c:(c["correct"],c["auc"]))
    print("Frozen recipe:",chosen,flush=True)
    spec = schema(histories)
    full = dataset(histories,spec,True)
    nets = [train(spec,full,chosen["epoch"],seed) for seed in (7,31)]
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(schema=spec,weights=[net.state_dict() for net in nets],blend=chosen["weight"]),MODEL)
    _bundle.cache_clear()
    val = read_course_splits(DEFAULT_DATA_PATH,VALIDATION_SHEET)[VALIDATION_SHEET].histories
    assert histories.keys().isdisjoint(val)
    validation = dataset(val,spec)
    _,common,_,truth = audit(val)
    old,check = MasteryModel.load().score_histories(val)
    np.testing.assert_array_equal(truth,check)
    np.testing.assert_array_equal(truth,validation[3][validation[4]].numpy())
    standalone = np.mean([probabilities(net,validation) for net in nets],axis=0)
    p = old+chosen["weight"]*(standalone-old)
    right, previous = (p>=.5)==truth, (old>=.5)==truth
    offset, sizes, gains = 0, [], []
    for seq in val.values():
        n = len(seq)-1
        for i in {1,max(1,n//2),n} if n>0 else ():
            np.testing.assert_allclose(predict(seq[:i],seq[i]),p[offset+i-1],atol=2e-6,rtol=0)
        sizes.append(n)
        gains.append(int(right[offset:offset+n].sum()-previous[offset:offset+n].sum()))
        offset += n
    draws = np.random.default_rng(42).integers(len(sizes),size=(3000,len(sizes)))
    shifts = np.asarray(gains)[draws].sum(axis=1)/np.asarray(sizes)[draws].sum(axis=1)
    result = dict(holdout_students=len(hold),holdout_baseline=scores(y,baseline),holdout_options=options,
                  chosen=chosen, seeds=[7,31], threshold=.5, validation_targets=len(truth),
                  baseline=scores(truth,old),attention_only=scores(truth,standalone),candidate=scores(truth,p),
                  common_total=int(common.sum()),common_fixed=int((right&common).sum()),
                  corrected=int((right&~previous).sum()),introduced=int((~right&previous).sum()),
                  paired_student_bootstrap_interval=np.quantile(shifts,[.025,.975]).tolist())
    REPORT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "holdout_options"},indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
