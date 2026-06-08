"""Shared test fixtures."""

import pytest


@pytest.fixture
def sample_arabic_texts():
    return {
        "positive": "هذا المنتج رائع جداً أنصح الجميع بتجربته",
        "negative": "خدمة سيئة للغاية لن أتعامل معهم مرة أخرى",
        "neutral": "تم إطلاق المنتج الجديد في المتاجر اليوم",
        "gulf": "والله الخدمة ممتازة يا خوي",
        "egypt": "المنتج ده تحفة والله العظيم",
    }
