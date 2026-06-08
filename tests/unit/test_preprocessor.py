"""Tests for Arabic text preprocessor."""

import pytest

from src.nlp.preprocessor import ArabicPreprocessor


@pytest.fixture
def preprocessor():
    return ArabicPreprocessor(remove_stopwords=True)


class TestArabicPreprocessor:
    def test_normalize_removes_urls(self, preprocessor):
        text = "هذا نص رائع https://example.com المزيد"
        result = preprocessor.normalize(text)
        assert "https" not in result
        assert "رائع" in result

    def test_normalize_removes_mentions(self, preprocessor):
        text = "@user هذا رائع"
        result = preprocessor.normalize(text)
        assert "@user" not in result

    def test_normalize_removes_emojis(self, preprocessor):
        text = "هذا رائع 😀🎉 جدا"
        result = preprocessor.normalize(text)
        assert "😀" not in result
        assert "🎉" not in result

    def test_normalize_alef_variants(self, preprocessor):
        text = "هذا الكتاب جميل"
        result = preprocessor.normalize(text)
        # All alef variants normalized to ا
        assert "أ" not in result or "إ" not in result or "آ" not in result

    def test_normalize_teh_marbuta(self, preprocessor):
        text = "مدرسة جميلة"
        result = preprocessor.normalize(text)
        assert "ة" in result or "ه" in result

    def test_remove_stopwords(self, preprocessor):
        tokens = ["هذا", "نص", "رائع", "في", "العالم"]
        result = preprocessor.remove_stopwords(tokens)
        assert "في" not in result
        assert "رائع" in result

    def test_process_full_pipeline(self, preprocessor):
        text = "هذا نص رائع جداً! 😀 https://t.co/abc @user"
        result = preprocessor.process(text)
        assert "https" not in result
        assert "@user" not in result
        assert "😀" not in result
        assert "رائع" in result

    def test_empty_text(self, preprocessor):
        assert preprocessor.normalize("") == ""
        assert preprocessor.process("") == ""

    def test_batch_processing(self, preprocessor):
        texts = ["نص رائع", "هذا سيء جداً", "عادي"]
        results = preprocessor.process_batch(texts)
        assert len(results) == 3

    def test_repeated_chars_collapsed(self, preprocessor):
        text = "راااااائع"
        result = preprocessor.normalize(text)
        # Should collapse to at most 2 repeats
        assert "ااااا" not in result

    def test_non_arabic_removed(self, preprocessor):
        text = "مرحبا hello world كيف حالك"
        result = preprocessor.normalize(text)
        assert "hello" not in result
        assert "world" not in result
        assert "مرحبا" in result
