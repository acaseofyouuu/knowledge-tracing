import json
from pathlib import Path

from predict import predict


def main() -> None:
    example_path = Path(__file__).parent / "examples" / "answer_history.json"
    with example_path.open(encoding="utf-8") as example_file:
        example = json.load(example_file)

    history, target = example["history"], example["target"]
    probability = predict(history, target)
    print(json.dumps({"history_length": len(history), "probability": round(probability, 6)}))


if __name__ == "__main__":
    main()
