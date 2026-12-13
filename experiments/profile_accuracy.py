"""Compare student-profile models using a student holdout inside the training split."""

import json
from functools import cache
from pathlib import Path
from random import Random

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.sequence_accuracy import Histories, count_contexts, features
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.history_model import HistoryLogistic, MODEL_PATH
from src.prediction_examples import HistoryAnswer, TargetQuestion, iter_prediction_examples

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "data" / "accuracy-experiment" / "profile.joblib"
REPORT = ROOT / "reports" / "profile_accuracy.json"
STAGES = (10, 30, 60, 100, 160)


def fit_profiles(histories: Histories) -> dict:
    """Learn cohort-level item rates and choice frequencies. Store only aggregates."""
    item_ids = sorted({answer["item_id"] for seq in histories.values() for answer in seq})
    index = {item: i for i, item in enumerate(item_ids)}
    shape = (len(histories), len(index))
    seen, hits = np.zeros(shape), np.zeros(shape)
    choices = np.zeros((len(histories), len(STAGES) + 1, len(index)))
    for student, seq in enumerate(histories.values()):
        items = [index[a["item_id"]] for a in seq]
        np.add.at(seen[student], items, 1)
        np.add.at(hits[student], items, [a["correct"] for a in seq])
        np.add.at(choices[student], (np.searchsorted(STAGES, np.arange(len(seq)), side="right"), items), 1)

    overall = (hits.sum() + 1) / (seen.sum() + 2)
    item_rate = (hits.sum(axis=0) + 8 * overall) / (seen.sum(axis=0) + 8)
    residual = (hits - seen * item_rate) / np.sqrt(1 + seen * item_rate * (1 - item_rate))
    exposure = np.log1p(seen)
    signatures = np.column_stack([
        (residual - residual.mean(axis=0)) / (0.3 + residual.std(axis=0)),
        (exposure - exposure.mean(axis=0)) / (0.3 + exposure.std(axis=0)),
    ])
    choice_prior = choices.sum(axis=0) + 1
    choice_prior /= choice_prior.sum(axis=1, keepdims=True)
    groups = []
    for k in (4, 12, 28):
        membership = KMeans(n_clusters=k, n_init=5, random_state=42).fit_predict(signatures)
        rates, log_choices = [], []
        for g in range(k):
            mask = membership == g
            n, c = seen[mask].sum(axis=0), hits[mask].sum(axis=0)
            rates.append(np.append((c + 14 * item_rate) / (n + 14), (c.sum() + 14 * overall) / (n.sum() + 14)))
            freq = choices[mask].sum(axis=0) + 70 * choice_prior
            freq /= freq.sum(axis=1, keepdims=True)
            log_choices.append(np.column_stack([np.log(freq / choice_prior), np.zeros(freq.shape[0])]))
        groups.append((np.log(np.bincount(membership, minlength=k) / len(membership)),
                       np.asarray(rates).T, np.stack(log_choices, axis=-1)))
    return {"index": index, "groups": groups}


def profile_features(history: list[HistoryAnswer], profiles: dict, target: TargetQuestion | None = None):
    items = [a["item_id"] for a in history]
    if target is not None:
        items.append(target["item_id"])
    q = [profiles["index"].get(item, -1) for item in items]
    stages = np.searchsorted(STAGES, np.arange(len(q)), side="right")
    # Row t uses the current question and only labels strictly before t.
    labels = np.array([a["correct"] for a in history[:len(q) - 1]], dtype=bool)
    columns = []
    for log_prior, rates, choice in profiles["groups"]:
        p = rates[q]
        revealed = np.where(labels[:, None], np.log(p[:-1]), np.log1p(-p[:-1]))
        past_outcomes = np.vstack([np.zeros(len(log_prior)), np.cumsum(revealed, axis=0)])
        choices = np.cumsum(choice[stages, q], axis=0)
        recent = past_outcomes.copy()
        recent[20:] -= past_outcomes[:-20]
        for evidence in (0.25 * past_outcomes, 0.15 * choices,
                         0.35 * past_outcomes + 0.12 * choices, 0.7 * recent + 0.12 * choices):
            logits = log_prior + evidence
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
            columns.append((weights * p).sum(axis=1) / weights.sum(axis=1))
    return np.column_stack(columns)


def student_rows(seq, counts, excluded, profiles, target=None):
    base = list(features(seq, counts, excluded, target))
    rows, labels = zip(*base)
    numeric = np.asarray(rows, dtype=np.float32)
    latent = profile_features(seq, profiles, target)
    if seq:
        latent = latent[1:]
    return np.column_stack([numeric[:, :-1], latent, numeric[:, -1]]).astype(np.float32), labels


def matrix(histories, counts, profiles, excluded=None):
    blocks, labels = [], []
    for seq in histories.values():
        if len(seq) < 2:
            continue
        block, truth = student_rows(seq, counts, excluded or {}, profiles)
        blocks.append(block)
        labels.extend(truth)
    return np.vstack(blocks), np.asarray(labels, dtype=np.int8)


def training_matrix(histories):
    keys = sorted(histories)
    Random(71).shuffle(keys)
    counts = dict(count_contexts(histories))
    blocks, labels = [], []
    for fold in range(5):
        ids = set(keys[fold::5])
        held = {i: histories[i] for i in keys if i in ids}
        fit = {i: histories[i] for i in keys if i not in ids}
        block, truth = matrix(held, counts, fit_profiles(fit), count_contexts(held))
        blocks.append(block)
        labels.append(truth)
    return np.vstack(blocks), np.concatenate(labels), counts, fit_profiles(histories)


def estimator(leaves, feature_count):
    return HistGradientBoostingClassifier(
        max_leaf_nodes=leaves, min_samples_leaf=80, l2_regularization=5, max_iter=200,
        learning_rate=0.06, categorical_features=[feature_count - 1], early_stopping=False, random_state=42,
    )


def scores(labels, p):
    correct = int(np.sum((p >= 0.5) == labels))
    return {"correct": correct, "accuracy": correct / len(labels), "auc": float(roc_auc_score(labels, p))}


def infer(bundle, history, target):
    rows, _ = student_rows(history, bundle["counts"], {}, bundle["profiles"], target)
    return float(bundle["model"].predict_proba(rows[-1:])[0, 1])


@cache
def _bundle():
    return joblib.load(ARTIFACT)


def predict(history: list[HistoryAnswer], target: TargetQuestion) -> float:
    return infer(_bundle(), history, target)


def main():
    data = read_course_splits(DEFAULT_DATA_PATH)
    train, validation = data[TRAIN_SHEET].histories, data[VALIDATION_SHEET].histories
    keys = sorted(train)
    Random(42).shuffle(keys)
    hold = set(keys[:len(keys) // 5])
    fit = {s: seq for s, seq in train.items() if s not in hold}
    tune = {s: seq for s, seq in train.items() if s in hold}
    x, y, counts, profiles = training_matrix(fit)
    xt, yt = matrix(tune, counts, profiles)
    selection = {}
    for leaves in (8, 15, 31):
        candidate = estimator(leaves, x.shape[1]).fit(x, y)
        selection[leaves] = scores(yt, candidate.predict_proba(xt)[:, 1])
    chosen = max(selection, key=lambda n: (selection[n]["accuracy"], selection[n]["auc"]))
    print("Student holdout results:", selection, "selected:", chosen, flush=True)
    x, y, counts, profiles = training_matrix(train)
    model = estimator(chosen, x.shape[1]).fit(x, y)
    xv, yv = matrix(validation, counts, profiles)
    p = model.predict_proba(xv)[:, 1]
    official = scores(yv, p)
    original = HistoryLogistic.load(MODEL_PATH)
    delta, sizes = [], []
    offset = 0
    for seq in validation.values():
        old = np.array([original.probability(h, t) for h, t, _ in iter_prediction_examples(seq)])
        n = len(old)
        truth = yv[offset:offset + n]
        delta.append(int(np.sum((p[offset:offset+n] >= 0.5) == truth) - np.sum((old >= 0.5) == truth)))
        sizes.append(n)
        offset += n
    rng = np.random.default_rng(42)
    samples = rng.integers(len(sizes), size=(3000, len(sizes)))
    interval = np.quantile(np.array(delta)[samples].sum(axis=1) / np.array(sizes)[samples].sum(axis=1), [0.025, 0.975])
    bundle = {"counts": counts, "profiles": profiles, "model": model}
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACT, compress=3)
    saved = joblib.load(ARTIFACT)
    offset = 0
    for seq in validation.values():
        for i in {1, len(seq) - 1}:
            target = {"item_id": seq[i]["item_id"], "kc_ids": seq[i]["kc_ids"]}
            assert abs(infer(saved, seq[:i], target) - p[offset+i-1]) < 1e-10
        offset += len(seq) - 1
    result = {"holdout_students": len(tune), "inner_results": selection, "selected_leaves": chosen,
              "threshold": 0.5, "validation_students": len(validation), "validation_targets": len(yv),
              "validation": official, "net_additional_correct_vs_v1": sum(delta),
              "paired_student_bootstrap_95_interval_vs_v1": interval.tolist()}
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
