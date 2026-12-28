"""Amharic text cleaning, optional homophone normalization, segmentation, and tokenization.

Raw text and reference summaries are never mutated in place.
"""

from __future__ import annotations

import re

# Ethiopic punctuation (includes wordspace U+1361, full stop U+1362, comma U+1363, etc.)
ETHIOPIC_PUNCT_RE = re.compile(r"[፡።፣፤፥፦፧፨]")
# ASCII punctuation + Unicode quotes/guillemets/bullets/ellipsis/dashes found in BBC Amharic
GENERAL_PUNCT_RE = re.compile(
    r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~“”‘’«»‹›•…–—]"""
)
WHITESPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"[።!?]+")

# Amharic Fidel homophone folding table:
#   - ሐ/ኀ families -> ሀ family (with 1st & 4th order ሃ/ሓ/ኃ -> ሀ)
#   - ሠ family     -> ሰ family (including ሧ -> ሷ)
#   - ዐ family     -> አ family (with 1st & 4th order ኣ/ዓ -> አ)
#   - ፀ family     -> ጸ family (including ፇ -> ጿ)
#   - ሗ            -> ኋ
_HOMOPHONE_MAP = str.maketrans(
    {
        # ሀ / ሐ / ኀ
        "ሃ": "ሀ",
        "ሐ": "ሀ",
        "ሑ": "ሁ",
        "ሒ": "ሂ",
        "ሓ": "ሀ",
        "ሔ": "ሄ",
        "ሕ": "ህ",
        "ሖ": "ሆ",
        "ሗ": "ኋ",
        "ኀ": "ሀ",
        "ኁ": "ሁ",
        "ኂ": "ሂ",
        "ኃ": "ሀ",
        "ኄ": "ሄ",
        "ኅ": "ህ",
        "ኆ": "ሆ",
        # ሠ -> ሰ
        "ሠ": "ሰ",
        "ሡ": "ሱ",
        "ሢ": "ሲ",
        "ሣ": "ሳ",
        "ሤ": "ሴ",
        "ሥ": "ስ",
        "ሦ": "ሶ",
        "ሧ": "ሷ",
        # አ / ዐ
        "ኣ": "አ",
        "ዐ": "አ",
        "ዑ": "ኡ",
        "ዒ": "ኢ",
        "ዓ": "አ",
        "ዔ": "ኤ",
        "ዕ": "እ",
        "ዖ": "ኦ",
        # ፀ -> ጸ
        "ፀ": "ጸ",
        "ፁ": "ጹ",
        "ፂ": "ጺ",
        "ፃ": "ጻ",
        "ፄ": "ጼ",
        "ፅ": "ጽ",
        "ፆ": "ጾ",
        "ፇ": "ጿ",
    }
)


def normalize_homophones(text: str) -> str:
    """Fold standard Amharic homophone characters without mutating the input string.

    Enabled only as an explicit option so raw vs. normalized experiments can be compared.
    """
    return text.translate(_HOMOPHONE_MAP)


def clean_text(text: str, use_homophone_norm: bool = False) -> str:
    """Return a cleaned copy of Amharic text suitable for tokenization and TF-IDF."""
    cleaned = ETHIOPIC_PUNCT_RE.sub(" ", text)
    cleaned = GENERAL_PUNCT_RE.sub(" ", cleaned)
    if use_homophone_norm:
        cleaned = normalize_homophones(cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def segment_sentences(text: str) -> list[str]:
    """Split raw Amharic text into sentences on Ethiopic full stop / ! / ?.

    Preserves each sentence's original characters (apart from outer whitespace).
    """
    sentences = SENTENCE_SPLIT_RE.split(text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def tokenize_words(
    text: str,
    use_homophone_norm: bool = False,
    already_cleaned: bool = False,
) -> list[str]:
    """Tokenize Amharic text on whitespace after cleaning (unless already cleaned)."""
    processed = text if already_cleaned else clean_text(text, use_homophone_norm=use_homophone_norm)
    if already_cleaned and use_homophone_norm:
        processed = normalize_homophones(processed)
    return processed.split() if processed else []


def clean_dataset(dataset: list[dict[str, str]]) -> list[dict[str, str]]:
    """Remove empty or duplicate entries while returning shallow copies (raw data intact)."""
    seen: set[tuple[str, str]] = set()
    docs: list[dict[str, str]] = []
    for document in dataset:
        text = document.get("text", "")
        summary = document.get("summary", "")
        if not text.strip() or not summary.strip():
            continue
        key = (text.strip(), summary.strip())
        if key in seen:
            continue
        seen.add(key)
        docs.append(dict(document))
    return docs


def split_dataset(
    dataset: list[dict[str, str]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Fallback split helper (70/20/10 by default).

    NOTE: For XL-Sum experiments, prefer the official train/val/test splits via
    ``utils.loader.load_all_splits()`` to avoid data leakage.
    """
    size = len(dataset)
    train_end = int(size * train_ratio)
    val_end = train_end + int(size * val_ratio)
    return dataset[:train_end], dataset[train_end:val_end], dataset[val_end:]
