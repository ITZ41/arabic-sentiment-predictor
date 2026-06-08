"""Arabic sentiment classifier — fine-tuned CAMeL-BERT."""

from __future__ import annotations

import torch
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from configs.settings import settings
from src.models.database import DialectLabel, SentimentLabel

# CAMeL-BERT sentiment label mapping
SENTIMENT_LABEL_MAP: dict[str, SentimentLabel] = {
    "positive": SentimentLabel.POSITIVE,
    "negative": SentimentLabel.NEGATIVE,
    "neutral": SentimentLabel.NEUTRAL,
    "pos": SentimentLabel.POSITIVE,
    "neg": SentimentLabel.NEGATIVE,
    "neu": SentimentLabel.NEUTRAL,
}


class SentimentClassifier:
    """Arabic sentiment classifier with confidence thresholding."""

    MODEL_VERSION = "sentiment-model-v1.0.0"

    def __init__(
        self,
        model_path: str | None = None,
        device: str | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        self.model_path = model_path or settings.sentiment_model_path
        self.device = self._resolve_device(device or settings.device)
        self.confidence_threshold = (
            confidence_threshold or settings.confidence_threshold
        )
        self._pipeline = None
        self._loaded = False

    @staticmethod
    def _resolve_device(device: str) -> int:
        if device == "auto":
            return 0 if torch.cuda.is_available() else -1
        if device == "cuda":
            return 0
        return -1

    def load(self) -> None:
        """Lazy-load the HF pipeline."""
        if self._loaded:
            return

        logger.info(f"Loading sentiment model: {self.model_path} on device={self.device}")
        self._pipeline = pipeline(
            "sentiment-analysis",
            model=self.model_path,
            tokenizer=self.model_path,
            device=self.device,
            batch_size=settings.batch_size,
            top_k=None,  # return all scores
        )
        self._loaded = True
        logger.info("Sentiment model loaded")

    def predict(
        self, text: str, dialect: DialectLabel | None = None
    ) -> dict[str, float | str]:
        """
        Predict sentiment for a single text.

        Returns:
            {
                "label": "positive" | "negative" | "neutral",
                "confidence": float,
                "positive_score": float,
                "negative_score": float,
                "neutral_score": float,
                "model_version": str,
            }
        """
        self.load()
        results = self._predict_batch([text])
        return results[0]

    def predict_batch(
        self, texts: list[str]
    ) -> list[dict[str, float | str]]:
        """Predict sentiment for a batch of texts."""
        self.load()
        return self._predict_batch(texts)

    def _predict_batch(
        self, texts: list[str]
    ) -> list[dict[str, float | str]]:
        """Core batch prediction with confidence thresholding."""
        raw_results: list[list[dict[str, str | float]]] = self._pipeline(  # type: ignore
            texts, truncation=True, max_length=256
        )

        outputs = []
        for result_list in raw_results:
            # Build score map
            scores: dict[str, float] = {}
            for item in result_list:
                label_key = item["label"].lower()
                mapped = SENTIMENT_LABEL_MAP.get(label_key, label_key)
                scores[mapped] = item["score"]

            # Find top label
            top_label = max(scores, key=scores.get)  # type: ignore
            top_confidence = scores[top_label]

            # Apply threshold — if below, mark as neutral
            if top_confidence < self.confidence_threshold:
                final_label = SentimentLabel.NEUTRAL
            else:
                final_label = top_label

            outputs.append({
                "label": final_label,
                "confidence": top_confidence,
                "positive_score": scores.get(SentimentLabel.POSITIVE, 0.0),
                "negative_score": scores.get(SentimentLabel.NEGATIVE, 0.0),
                "neutral_score": scores.get(SentimentLabel.NEUTRAL, 0.0),
                "model_version": self.MODEL_VERSION,
            })

        return outputs
