import json
from pathlib import Path

from predict import predict


def main() -> None:
    example_path = Path(__file__).parent / "examples" / "answer_history.json"
    with example_path.open(encoding="utf-8") as example_file:
        history = json.load(example_file)

    probability = predict(history)
    print(json.dumps({"history_length": len(history), "probability": round(probability, 6)}))


if __name__ == "__main__":
    main()
