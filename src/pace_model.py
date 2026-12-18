from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib

from experiments import history_pace as pace

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "history_pace.joblib"


def has_past_times(history):
    return any(pace.timestamp(a, "end_time") is not None for a in reversed(history))


@cache
def load():
    return joblib.load(MODEL_PATH)


def fit_and_save(histories):
    x, y, stats = pace.training_matrix(histories)
    tree = pace.cat.classifier(depth=5, iterations=750).fit(x, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=MODEL_PATH.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        joblib.dump((tree, stats, .4), temporary, compress=3)
        temporary.replace(MODEL_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    load.cache_clear()


def probability(history, target, basic):
    if has_past_times(history):
        return pace.adjust_probability(history, target, basic, load())
    return basic


def score_histories(histories, basic):
    """Apply the same per-prefix availability rule as the single-target interface."""
    net, stats, weight = load()
    rows, _ = pace.matrix(histories, stats)
    timed = net.predict_proba(rows, thread_count=4)[:, 1]
    result = basic.copy()
    i = 0
    for history in histories.values():
        available = False
        for record in history[:-1]:
            available = available or pace.timestamp(record, "end_time") is not None
            if available:
                result[i] += weight * (timed[i] - basic[i])
            i += 1
    return result
