# Document Classifier

An AI/ML project to train a model that classifies documents into categories based on their content.

Built as part of an internship project.

## Overview

The goal of this project is to build a machine learning model capable of automatically sorting documents (e.g. invoices, contracts, resumes, reports, letters) into predefined categories. The project covers the full ML workflow: data collection, preprocessing, model training, evaluation, and inference.

## Planned Approach

1. **Data collection** — gather a labeled dataset of documents across multiple classes.
2. **Preprocessing** — extract text (OCR if needed), clean, tokenize, and vectorize.
3. **Modeling** — start with a baseline (e.g. TF-IDF + logistic regression / SVM), then experiment with transformer-based models (e.g. DistilBERT, LayoutLM) if performance demands it.
4. **Evaluation** — measure accuracy, precision, recall, F1 per class; analyze confusion matrix.
5. **Inference** — expose a simple interface (CLI or small API) to classify new documents.

## Project Structure

```
doc-classifier/
├── data/              # raw and processed datasets (gitignored)
├── notebooks/         # exploration and experimentation
├── src/               # training, preprocessing, inference code
├── models/            # saved model artifacts (gitignored)
├── requirements.txt
└── README.md
```

*(Structure will be filled in as the project progresses.)*

## Setup

```bash
# clone the repo
git clone https://github.com/DTS-11/document-classifier-model.git
cd document-classifier-model

# create a virtual environment
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate   # macOS/Linux

# install dependencies
pip install -r requirements.txt
```

## Usage

*To be added once training and inference scripts are implemented.*

```bash
# example (planned)
python src/train.py --data data/processed --out models/
python src/predict.py --model models/best.pkl --input path/to/document.pdf
```

## Tech Stack (tentative)

- Python 3.10+
- scikit-learn — baseline models
- PyTorch / Hugging Face Transformers — deep learning models
- pandas, numpy — data handling
- pytesseract / pdfplumber — text extraction from PDFs and images

## Status

Early stage — repository just initialized. Dataset and baseline model coming next.

## License

For internship/educational use.
