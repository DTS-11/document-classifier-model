from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.data import load_dataset
from src.pipeline import PipelineConfig, build_pipeline

logger = logging.getLogger(__name__)


def train(
    data_dir: Path,
    output_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    texts, labels = load_dataset(data_dir)
    class_labels = sorted(set(labels))

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    pipeline = build_pipeline(PipelineConfig(random_state=random_state))
    logger.info("Fitting pipeline on %d training samples", len(x_train))
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    report = classification_report(
        y_test,
        predictions,
        labels=class_labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=class_labels)

    model_path = output_dir / "model.joblib"
    report_path = output_dir / "report.json"
    matrix_path = output_dir / "confusion_matrix.json"

    joblib.dump(pipeline, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    matrix_path.write_text(
        json.dumps({"labels": class_labels, "matrix": matrix.tolist()}, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "Test accuracy: %.4f | macro F1: %.4f",
        report["accuracy"],
        report["macro avg"]["f1-score"],
    )
    logger.info("Saved model to %s", model_path)
    logger.info("Saved metrics to %s", report_path)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the document classifier")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Root directory containing one subfolder per class",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Directory to write the trained model and metrics",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    args = parse_args()
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
