"""Text normalisation shared by the contamination detector and the answer extractor."""

from __future__ import annotations

import re
import unicodedata

_ARABIC_MARKS = re.compile("[ً-ٰٟـ]")  # diacritics, dagger alef, tatweel
_ARABIC_FOLD = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"}
)
_NOT_WORD = re.compile(r"[^\w]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Lower-case, fold Arabic letter variants, drop diacritics and punctuation.

    The result is a space-separated string of word tokens, so two copies of the same sentence
    that differ only in punctuation, spacing, case or Arabic spelling variants compare equal.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = _ARABIC_MARKS.sub("", text).translate(_ARABIC_FOLD)
    text = text.replace("_", " ")
    return _NOT_WORD.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    return normalize_text(text).split()
