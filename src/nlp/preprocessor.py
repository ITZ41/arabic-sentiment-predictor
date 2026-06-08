"""Arabic text preprocessing — CAMeL Tools + custom normalization."""

from __future__ import annotations

import re
import unicodedata

from camel_tools.tokenizers.word import simple_word_tokenize
from camel_tools.utils.normalize import (
    normalize_alef_maksura_ar,
    normalize_alef_ar,
    normalize_teh_marbuta_ar,
)
from loguru import logger

# Arabic stop words — extended list
ARABIC_STOP_WORDS: set[str] = {
    "في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "التي",
    "الذي", "الذين", "هو", "هي", "هم", "هن", "نحن", "أنت", "أنا", "كان",
    "كانت", "يكون", "أن", "لا", "ما", "لم", "لن", "قد", "و", "أو", "ثم",
    "لكن", "إذا", "حتى", "كل", "بعض", "غير", "بين", "فوق", "تحت", "بعد",
    "قبل", "حول", "خلال", "بسبب", "بدون", "عند", "أي", "أيضا", "هناك",
    "كانت", "كما", "لذلك", "لكن", "بل", "ليس", "سوى", "فقط", "لقد",
    "قد", "لا", "ما", "لم", "لن", "إن", "أن", "لو", "لولا", "لعل",
}

# Regex patterns
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "♀-♂"
    "☀-⭕"
    "‍"
    "⏏"
    "⏩"
    "⌚"
    "️"
    "〰"
    "]+",
    flags=re.UNICODE,
)

_NON_ARABIC_PATTERN = re.compile(
    r"[^؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿\s]"
)

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_MENTION_PATTERN = re.compile(r"@\w+")
_HASHTAG_SYMBOL = re.compile(r"#")
_REPEATED_CHAR = re.compile(r"(.)\1{2,}")
_WHITESPACE = re.compile(r"\s+")


class ArabicPreprocessor:
    """Full Arabic text preprocessing pipeline."""

    def __init__(self, remove_stopwords: bool = True) -> None:
        self.remove_stopwords = remove_stopwords

    def normalize(self, text: str) -> str:
        """Apply all normalization steps in order."""
        if not text:
            return ""

        # 1. Unicode NFC normalization
        text = unicodedata.normalize("NFC", text)

        # 2. Remove URLs
        text = _URL_PATTERN.sub("", text)

        # 3. Remove mentions
        text = _MENTION_PATTERN.sub("", text)

        # 4. Remove hashtag symbol (keep text)
        text = _HASHTAG_SYMBOL.sub("", text)

        # 5. Remove emojis
        text = _EMOJI_PATTERN.sub("", text)

        # 6. CAMeL normalization: Alef variants → ا, Ya → ى, Teh Marbuta → ة
        text = normalize_alef_ar(text)
        text = normalize_alef_maksura_ar(text)
        text = normalize_teh_marbuta_ar(text)

        # 7. Remove non-Arabic characters (keep spaces)
        text = _NON_ARABIC_PATTERN.sub(" ", text)

        # 8. Collapse repeated characters (e.g. "يييي" → "ي")
        text = _REPEATED_CHAR.sub(r"\1\1", text)

        # 9. Normalize whitespace
        text = _WHITESPACE.sub(" ", text).strip()

        return text

    def tokenize(self, text: str) -> list[str]:
        """Tokenize using CAMeL simple_word_tokenize."""
        return simple_word_tokenize(text)

    def remove_stopwords(self, tokens: list[str]) -> list[str]:
        """Filter Arabic stop words."""
        return [t for t in tokens if t not in ARABIC_STOP_WORDS]

    def process(self, text: str) -> str:
        """Full pipeline: normalize → tokenize → optional stopword removal → rejoin."""
        normalized = self.normalize(text)
        tokens = self.tokenize(normalized)

        if self.remove_stopwords:
            tokens = self.remove_stopwords(tokens)

        return " ".join(tokens)

    def process_batch(self, texts: list[str]) -> list[str]:
        """Process a batch of texts."""
        return [self.process(t) for t in texts]
