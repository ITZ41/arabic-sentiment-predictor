"""Arabic dialect detection using fine-tuned MARBERT/AraBERT."""

from __future__ import annotations

from functools import lru_cache

import torch
from loguru import logger
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from configs.settings import settings
from src.models.database import DialectLabel

# Label mapping for MARBERT dialect classification
DIALECT_LABEL_MAP: dict[int, DialectLabel] = {
    0: DialectLabel.MSA,
    1: DialectLabel.GULF,
    2: DialectLabel.EGYPTIAN,
    3: DialectLabel.LEVANTINE,
    4: DialectLabel.MAGHREBI,
}


class DialectDetector:
    """Detect Arabic dialect using a fine-tuned transformer."""

    def __init__(
        self,
        model_path: str | None = None,
        device: str | None = None,
    ) -> None:
        self.model_path = model_path or settings.dialect_model_path
        self.device = self._resolve_device(device or settings.device)
        self.tokenizer: AutoTokenizer | None = None
        self.model: AutoModelForSequenceClassification | None = None
        self._loaded = False

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def load(self) -> None:
        """Lazy-load model and tokenizer."""
        if self._loaded:
            return

        logger.info(f"Loading dialect model: {self.model_path} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path
        ).to(self.device)
        self.model.eval()
        self._loaded = True
        logger.info("Dialect model loaded")

    @torch.no_grad()
    def predict(self, text: str) -> tuple[DialectLabel, float]:
        """Predict dialect for a single text. Returns (label, confidence)."""
        self.load()

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        ).to(self.device)

        outputs = self.model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        confidence, predicted_idx = torch.max(probs, dim=-1)

        label = DIALECT_LABEL_MAP.get(
            predicted_idx.item(), DialectLabel.UNKNOWN
        )
        return label, confidence.item()

    @torch.no_grad()
    def predict_batch(self, texts: list[str]) -> list[tuple[DialectLabel, float]]:
        """Predict dialect for a batch of texts."""
        self.load()

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        ).to(self.device)

        outputs = self.model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        confidences, predicted_idxs = torch.max(probs, dim=-1)

        results = []
        for idx, conf in zip(predicted_idxs, confidences):
            label = DIALECT_LABEL_MAP.get(idx.item(), DialectLabel.UNKNOWN)
            results.append((label, conf.item()))

        return results
