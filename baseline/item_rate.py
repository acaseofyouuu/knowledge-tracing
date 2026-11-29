import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from src.prediction_examples import HistoryAnswer

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "item_rate.json"


@dataclass(frozen=True)
class ItemRate:
    global_rate: float
    item_rates: dict[int, float]

    @classmethod
    def fit(cls, answers: Iterable[HistoryAnswer]) -> "ItemRate":
        counts: Counter[int] = Counter()
        correct_counts: Counter[int] = Counter()
        for answer in answers:
            item_id = answer["item_id"]
            counts[item_id] += 1
            correct_counts[item_id] += answer["correct"]

        total = counts.total()
        if not total:
            raise ValueError("Cannot fit the item-rate baseline without training answers")

        return cls(
            global_rate=correct_counts.total() / total,
            item_rates={item_id: correct_counts[item_id] / count for item_id, count in counts.items()},
        )

    @classmethod
    def load(cls, path: Path) -> "ItemRate":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["global_rate"], {int(key): rate for key, rate in data["item_rates"].items()})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"global_rate": self.global_rate, "item_rates": self.item_rates}
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def probability(self, item_id: int) -> float:
        return self.item_rates.get(item_id, self.global_rate)
