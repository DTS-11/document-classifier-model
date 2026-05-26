# Document Classifier

An AI/ML project that trains a model to classify documents into categories based on their text content.

Built as part of an internship project.

## Overview

This project trains a supervised text classifier that assigns each document to one of a fixed set of classes (for example: `invoice`, `contract`, `resume`, `report`, `letter`). The baseline pipeline uses TF-IDF features with a logistic regression classifier, which is strong, fast, and serves as a benchmark for any future deep-learning model.

## Project Structure

```
doc-classifier/
├── data/                 # raw documents (gitignored), one subfolder per class
├── models/               # trained model artifacts and metrics (gitignored)
├── src/
│   ├── __init__.py
│   ├── data.py           # dataset loading and text extraction
│   ├── pipeline.py       # TF-IDF + classifier pipeline
│   ├── train.py          # training entry point
│   └── predict.py        # inference entry point
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```powershell
git clone https://github.com/DTS-11/document-classifier-model.git
cd document-classifier-model

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

## Dataset

This project uses the **BBC News Classification** dataset: 2,225 news articles across 5 classes.

| Class | Documents |
|---|---|
| business | 510 |
| sport | 511 |
| politics | 417 |
| tech | 401 |
| entertainment | 386 |

Download from Kaggle (search *"BBC Full Text Document Classification"*) and extract into `data/bbc/`.

## Data Layout

The loader expects one subfolder per class, each containing `.txt`, `.md`, or `.pdf` files:

```
data/bbc/
├── business/
│   ├── 001.txt
│   ├── 002.txt
│   └── ...
├── entertainment/
├── politics/
├── sport/
└── tech/
```

To use a different dataset, organize it the same way and point `--data-dir` at the root.

## Training

```powershell
python -m src.train --data-dir data/bbc --output-dir models
```

Optional flags:

| Flag | Default | Description |
|---|---|---|
| `--data-dir` | required | Root directory containing one subfolder per class |
| `--output-dir` | `models` | Where to save the model and metrics |
| `--test-size` | `0.2` | Fraction of data held out for evaluation |
| `--random-state` | `42` | Seed for reproducibility |

After training, `models/` will contain:

- `model.joblib` — serialized scikit-learn pipeline
- `report.json` — per-class precision, recall, F1, and overall accuracy
- `confusion_matrix.json` — confusion matrix with class labels

## Prediction

```powershell
python -m src.predict --model models/model.joblib --input path/to/document.pdf
```

Output:

```json
{
  "input": "path/to/document.pdf",
  "label": "invoice",
  "confidence": 0.92,
  "probabilities": {
    "contract": 0.04,
    "invoice": 0.92,
    "resume": 0.04
  }
}
```

## Baseline Results

Trained on BBC News with an 80/20 stratified split (`random_state=42`):

| Metric | Score |
|---|---|
| Accuracy | **0.987** |
| Macro F1 | **0.986** |

Per-class F1:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| business | 0.99 | 0.97 | 0.98 |
| entertainment | 0.99 | 1.00 | 0.99 |
| politics | 0.99 | 0.96 | 0.98 |
| sport | 0.99 | 1.00 | 1.00 |
| tech | 0.98 | 1.00 | 0.99 |

Full metrics are saved to `models/report.json` and `models/confusion_matrix.json` after each training run.

## Tech Stack

- Python 3.10+
- scikit-learn — TF-IDF vectorizer and logistic regression
- pdfplumber — PDF text extraction
- joblib — model serialization

## Roadmap

- Add a transformer-based model (DistilBERT / LayoutLM) for comparison.
- Add OCR support (Tesseract) for scanned documents.
- Add cross-validation and hyperparameter search.
- Expose a small REST API for batch inference.

## License

For internship and educational use.
