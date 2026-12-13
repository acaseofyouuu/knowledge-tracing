"""Train and evaluate CatBoost on chronological question and student features."""

from collections import defaultdict, deque
from functools import cache
import json
from math import exp, log, log1p
from random import Random

from catboost import CatBoostClassifier
import joblib
import numpy as np
import pandas as pd

from experiments import retry_accuracy as retry
from experiments.profile_accuracy import ROOT, scores
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.history_model import HistoryLogistic, MODEL_PATH
from src.prediction_examples import iter_prediction_examples, target_question

DIRECTORY = ROOT / "data" / "accuracy-experiment"
MODEL = DIRECTORY / "catboost.cbm"
COUNTS = DIRECTORY / "catboost-counts.joblib"
REPORT = ROOT / "reports" / "catboost_accuracy.json"
CATEGORIES = ["item", "skills", "previous_item", "first_item"]


def extra_rows(seq, tally, target=None):
    """Compute learner ability, local topic history, and question-order features before each answer."""
    ability = 0.
    recent_ability = 0.
    skills_seen = defaultdict(lambda: [0., 0, -1])
    history = []
    last_item = first_item = None
    consecutive = correct_streak = 0
    last_label = -1
    total_hits, total = tally[()]
    overall = (total_hits + 1) / (total + 2)
    for step, (answer, n, first, last, gap) in enumerate(retry.attempts(seq, target)):
        item, skills = answer["item_id"], sorted(set(answer["kc_ids"]))
        hits, attempts = tally.get((item,), (0, 0))
        q = (hits + 12 * overall) / (attempts + 12)
        intercept = log(q / (1 - q))
        skill_total = sum(skills_seen[s][0] for s in skills)
        skill_n = sum(skills_seen[s][1] for s in skills)
        skill_age = step - max((skills_seen[s][2] for s in skills), default=-1)
        if first_item is None:
            first_item = item
        change = item - last_item if last_item is not None else 0
        if step or target is not None and step == len(seq):
            local = []
            for width in (3, 12):
                nearby = [r for k, r in history[-40:] if abs(item - k) <= width]
                local.extend((len(nearby), sum(nearby) / (len(nearby) + 3)))
            yield [ability, recent_ability, intercept + ability, intercept + recent_ability,
                   skill_total / (skill_n + 3), log1p(skill_age), change, abs(change),
                   consecutive, correct_streak * (2 * last_label - 1), first_item - item,
                   *local, str(item), ",".join(map(str, skills)), str(last_item), str(first_item)]
        if step == len(seq):
            return
        y = answer["correct"]
        expected = 1 / (1 + exp(-intercept - ability))
        residual = y - expected
        ability += max(.06, .58 / (1 + .08 * step)) * residual
        recent_ability += .42 * (y - 1 / (1 + exp(-intercept - recent_ability)))
        for s in skills:
            state = skills_seen[s]
            state[0] += residual
            state[1] += 1
            state[2] = step
        history.append((item, residual))
        consecutive = consecutive + 1 if change == 1 else 0
        correct_streak = correct_streak + 1 if y == last_label else 1
        last_label, last_item = y, item


def student_rows(seq, tally, target=None):
    for base, extra in zip(retry.rows(seq, tally, target), extra_rows(seq, tally, target), strict=True):
        yield base[:-1] + extra


def frame(rows):
    data = pd.DataFrame(rows)
    n = data.shape[1] - len(CATEGORIES)
    data.columns = [f"x{i}" for i in range(n)] + CATEGORIES
    for name in CATEGORIES:
        data[name] = data[name].astype(object)
    return data


def matrix(histories, tally):
    rows, labels = [], []
    for seq in histories.values():
        rows.extend(student_rows(seq, tally))
        labels.extend(a["correct"] for a in seq[1:])
    return frame(rows), np.asarray(labels)


def training_matrix(histories):
    ids = sorted(histories)
    Random(71).shuffle(ids)
    blocks, labels = [], []
    for fold in range(5):
        held = set(ids[fold::5])
        reference = retry.counts({i: h for i, h in histories.items() if i not in held})
        block, y = matrix({i: h for i, h in histories.items() if i in held}, reference)
        blocks.append(block)
        labels.append(y)
    return pd.concat(blocks, ignore_index=True), np.concatenate(labels), retry.counts(histories)


def classifier(depth, iterations):
    return CatBoostClassifier(depth=depth, iterations=iterations, learning_rate=.045,
                              l2_leaf_reg=8, one_hot_max_size=255, random_seed=42,
                              cat_features=CATEGORIES, allow_writing_files=False, verbose=False,
                              thread_count=4)


@cache
def _bundle():
    return CatBoostClassifier().load_model(str(MODEL)), joblib.load(COUNTS)


def predict(history, target):
    model, tally = _bundle()
    row = deque(student_rows(history, tally, target), maxlen=1)[0]
    return float(model.predict_proba(frame([row]), thread_count=1)[0, 1])


def main():
    train = read_course_splits(DEFAULT_DATA_PATH, TRAIN_SHEET)[TRAIN_SHEET].histories
    ids = sorted(train)
    Random(42).shuffle(ids)
    held = set(ids[:len(ids) // 5])
    x, y, tally = training_matrix({i: h for i, h in train.items() if i not in held})
    xt, yt = matrix({i: h for i, h in train.items() if i in held}, tally)
    candidates = []
    for depth in (4, 6, 8):
        model = classifier(depth, 1000).fit(x, y)
        for trees in (300, 600, 1000):
            p = model.predict_proba(xt, ntree_end=trees, thread_count=4)[:, 1]
            candidates.append({"depth": depth, "iterations": trees, **scores(yt, p)})
        print("Completed internal holdout, depth", depth, flush=True)
    chosen = max(candidates, key=lambda m: (m["accuracy"], m["auc"]))
    print("Selected on training students:", chosen, flush=True)
    x, y, tally = training_matrix(train)
    model = classifier(chosen["depth"], chosen["iterations"]).fit(x, y)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL))
    joblib.dump(tally, COUNTS, compress=3)
    _bundle.cache_clear()
    val = read_course_splits(DEFAULT_DATA_PATH, VALIDATION_SHEET)[VALIDATION_SHEET].histories
    if not train.keys().isdisjoint(val):
        raise ValueError("Student overlap between training and validation")
    xv, labels = matrix(val, tally)
    p = model.predict_proba(xv, thread_count=4)[:, 1]
    original = HistoryLogistic.load(MODEL_PATH)
    sizes, delta = [], []
    offset = 0
    for seq in val.values():
        n = len(seq) - 1
        if n < 1:
            continue
        for i in {1, max(1, n//2), n}:
            np.testing.assert_allclose(predict(seq[:i], target_question(seq[i])), p[offset+i-1],
                                       rtol=0, atol=1e-10)
        old = np.array([original.probability(h, t) for h, t, _ in iter_prediction_examples(seq)])
        truth = labels[offset:offset+n]
        delta.append(np.sum((p[offset:offset+n] >= .5) == truth) - np.sum((old >= .5) == truth))
        sizes.append(n)
        offset += n
    samples = np.random.default_rng(42).integers(len(sizes), size=(3000, len(sizes)))
    shifts = np.array(delta)[samples].sum(axis=1) / np.array(sizes)[samples].sum(axis=1)
    result = {"inner_results": candidates, "selected": chosen, "holdout_students": len(held),
              "validation_targets": len(labels), "validation_students": len(val), "threshold": .5,
              "validation": scores(labels, p), "net_additional_correct_vs_v1": int(sum(delta)),
              "paired_student_bootstrap_95_interval_vs_v1": np.quantile(shifts, [.025, .975]).tolist()}
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["validation"], flush=True)


if __name__ == "__main__":
    main()
