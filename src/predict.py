from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib

from src.data import extract_text

logger = logging.getLogger(__name__)


def predict(model_path: Path, input_path: Path) -> dict[str, Any]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    pipeline = joblib.load(model_path)
    text = extract_text(input_path)
    if not text.strip():
        raise ValueError(f"No text could be extracted from {input_path}")

    label = pipeline.predict([text])[0]
    probabilities = pipeline.predict_proba([text])[0]
    classes = pipeline.classes_

    return {
        "input": str(input_path),
        "label": str(label),
        "confidence": float(probabilities.max()),
        "probabilities": {
            str(cls): float(prob) for cls, prob in zip(classes, probabilities)
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify a document")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/model.joblib"),
        help="Path to the trained model file",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the document to classify",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    args = parse_args()
    result = predict(args.model, args.input)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
