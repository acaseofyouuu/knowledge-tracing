"""Audit all validation targets, with denominators for every common-error count."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import blend_headroom as blend
from experiments import catboost_accuracy as cat
from experiments.retry_accuracy import attempts
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.mastery_model import MasteryModel


def audit(val):
    if blend.MODEL.is_file():
        main, secondary, _ = blend._bundle()
    else:
        train = read_course_splits(DEFAULT_DATA_PATH, TRAIN_SHEET)[TRAIN_SHEET].histories
        main, secondary = MasteryModel.load(), blend.fit_difficulty(train)
    p, y = blend.predictions(val, main, secondary)
    wrong = np.all((p >= .5) != y[:, None], axis=1)
    rows = []
    for seq in val.values():
        for t, (answer, n, first, last, gap) in enumerate(attempts(seq)):
            if t:
                item = answer["item_id"]
                hits, total = main.counts.get((item,), main.counts[()])
                difficulty = hits / total
                rows.append((item, "first" if n == 0 else "after_wrong" if last == 0 else "after_right",
                             "<10" if t < 10 else "10-49" if t < 50 else "50-99" if t < 100 else "100+",
                             "<.4" if difficulty < .4 else ".4-.6" if difficulty < .6 else
                             ".6-.8" if difficulty < .8 else ">=.8"))
    df = pd.DataFrame(rows, columns=["item", "attempt", "history", "training_item_rate"])
    df["fp"] = wrong & (y == 0)
    df["fn"] = wrong & (y == 1)
    df["common"] = wrong
    def grouped(key):
        g = df.groupby(key).agg(targets=("common", "size"), common=("common", "sum"),
                                fp=("fp", "sum"), fn=("fn", "sum"))
        g["rate"] = g.common / g.targets
        return g.sort_values("common", ascending=False)
    result = {k: grouped(k).to_dict("index") for k in ("attempt", "history", "training_item_rate")}
    result["top_items_by_count"] = grouped("item").head(10).to_dict("index")
    result.update(targets=len(y), common=int(wrong.sum()), fp=int(df.fp.sum()), fn=int(df.fn.sum()))
    return result, wrong, p, y


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        val = read_course_splits(DEFAULT_DATA_PATH, VALIDATION_SHEET)[VALIDATION_SHEET].histories
        report, *_ = audit(val)
        output = json.dumps(report, indent=2)
        (cat.ROOT / "reports" / "common_errors.json").write_text(output + "\n", encoding="utf-8")
        print(output)
