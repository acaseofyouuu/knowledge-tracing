import argparse
import json
from collections import Counter
from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from zipfile import BadZipFile

from baseline.item_rate import MODEL_PATH as BASELINE_PATH, ItemRate
from predict import predict
from src.course_data import DEFAULT_DATA_PATH, TRAIN_SHEET, VALIDATION_SHEET, read_course_splits
from src.history_model import MODEL_PATH
from src.prediction_examples import iter_prediction_examples

METRICS_PATH = Path(__file__).resolve().parents[1] / "reports" / "metrics.json"


def score_predictions(predictions: Iterable[tuple[float, int]]) -> dict[str, float | int]:
    positive: Counter[float] = Counter()
    negative: Counter[float] = Counter()
    correct = 0
    for probability, label in predictions:
        (positive if label else negative)[probability] += 1
        correct += (probability >= 0.5) == bool(label)

    positive_count, negative_count = positive.total(), negative.total()
    if not positive_count or not negative_count:
        raise ValueError("ROC-AUC requires both positive and negative labels")

    lower_negatives = 0
    wins_with_half_ties = 0
    for probability in sorted(positive.keys() | negative.keys()):
        # Count a positive-negative tie as half a win.
        wins_with_half_ties += positive[probability] * (2 * lower_negatives + negative[probability])
        lower_negatives += negative[probability]

    count = positive_count + negative_count
    return {
        "predictions": count,
        "auc": round(wins_with_half_ties / (2 * positive_count * negative_count), 4),
        "acc": round(correct / count, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check, train or evaluate on the student dataset.")
    parser.add_argument("command", choices=("check", "train", "eval"))
    parser.add_argument(
        "data", type=Path, nargs="?", default=DEFAULT_DATA_PATH,
        help="Path to the course XLSX file or student ZIP",
    )
    args = parser.parse_args()

    try:
        if args.command == "eval":
            validation = read_course_splits(args.data, VALIDATION_SHEET)[VALIDATION_SHEET]
            baseline = ItemRate.load(BASELINE_PATH)
            predictions = [
                (predict(history, target), baseline.probability(target["item_id"]), label)
                for student in validation.histories.values()
                for history, target, label in iter_prediction_examples(student)
            ]
            metrics = {
                "split": "validation",
                "model": "history_logistic",
                **score_predictions((model_score, label) for model_score, _, label in predictions),
                "baseline": {
                    "model": "item_rate",
                    **score_predictions((base_score, label) for _, base_score, label in predictions),
                },
            }
            result = json.dumps(metrics, indent=2)
            METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
            METRICS_PATH.write_text(result + "\n", encoding="utf-8")
            print(result)
        else:
            splits = read_course_splits(args.data)
            if args.command == "train":
                from src.train import fit_history_model

                histories = splits[TRAIN_SHEET].histories.values()
                baseline = ItemRate.fit(chain.from_iterable(histories))
                model = fit_history_model(histories)
                baseline.save(BASELINE_PATH)
                model.save(MODEL_PATH)
                print(f"Saved baseline to {BASELINE_PATH} and history model to {MODEL_PATH}")
            else:
                print(json.dumps({
                    "training": splits[TRAIN_SHEET].counts(),
                    "validation": splits[VALIDATION_SHEET].counts(),
                    "shared_students": 0,
                }, indent=2))
    except (BadZipFile, KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
