from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class PipelineConfig:
    max_features: int = 50_000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    sublinear_tf: bool = True
    inverse_regularization: float = 1.0
    max_iter: int = 1000
    random_state: int = 42


def build_pipeline(config: PipelineConfig | None = None) -> Pipeline:
    config = config or PipelineConfig()
    vectorizer = TfidfVectorizer(
        max_features=config.max_features,
        ngram_range=config.ngram_range,
        min_df=config.min_df,
        sublinear_tf=config.sublinear_tf,
        strip_accents="unicode",
        lowercase=True,
    )
    classifier = LogisticRegression(
        C=config.inverse_regularization,
        max_iter=config.max_iter,
        class_weight="balanced",
        random_state=config.random_state,
    )
    return Pipeline(steps=[("tfidf", vectorizer), ("classifier", classifier)])
