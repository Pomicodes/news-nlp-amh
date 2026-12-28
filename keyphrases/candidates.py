"""Shared sentence-bounded keyphrase candidate generation and overlap filtering.

Reused by both Phase 3 (TF-IDF keyphrase extraction) and Phase 6 (KeyBERT).
"""

from __future__ import annotations

import re
from typing import Sequence

from utils.preprocessor import clean_text, segment_sentences
from utils.stopwords import get_stopwords

# Matches tokens consisting purely of ASCII digits or Ethiopic numerals (፩–፼).
NUMERIC_TOKEN_RE = re.compile(r"^[\d\u1369-\u137C]+$")


def _is_numeric_token(token: str) -> bool:
    return bool(NUMERIC_TOKEN_RE.match(token))


def generate_candidates(
    text: str,
    ngram_range: tuple[int, int] = (1, 3),
    use_stopwords: bool = True,
    use_homophone_norm: bool = False,
    min_token_len: int = 2,
) -> list[str]:
    """Generate clean, contiguous, sentence-bounded n-gram candidate phrases.

    Design notes:
    - Generates n-grams strictly *inside* each sentence so phrases never cross
      sentence boundaries.
    - Rejects pure-numeric tokens, overly short tokens, and phrases that begin or
      end with an Amharic stopword (while allowing stopwords inside multi-word
      phrases such as compound expressions).
    - Deduplicates using the cleaned (and optionally homophone-normalized) key.
    """
    n_min, n_max = ngram_range
    if n_min < 1 or n_max < n_min:
        raise ValueError(f"Invalid ngram_range: {ngram_range!r}.")

    stopwords = get_stopwords(use_homophone_norm) if use_stopwords else frozenset()
    seen: set[str] = set()
    candidates: list[str] = []

    for sentence in segment_sentences(text):
        # Clean display tokens (preserve original homophone spelling for readability)
        display_tokens = clean_text(sentence, use_homophone_norm=False).split()
        norm_tokens = (
            clean_text(sentence, use_homophone_norm=True).split()
            if use_homophone_norm
            else display_tokens
        )
        # Keep index alignment guaranteed even if homophone folding were somehow unequal
        if len(display_tokens) != len(norm_tokens):
            norm_tokens = display_tokens

        num_tokens = len(display_tokens)
        for n in range(n_min, n_max + 1):
            if n > num_tokens:
                break
            for i in range(num_tokens - n + 1):
                d_slice = display_tokens[i : i + n]
                k_slice = norm_tokens[i : i + n]

                # Reject phrases starting or ending with a stopword
                if k_slice[0] in stopwords or k_slice[-1] in stopwords:
                    continue
                # Reject pure-numeric edge tokens or all-numeric phrases
                if _is_numeric_token(k_slice[0]) or _is_numeric_token(k_slice[-1]):
                    continue
                # Reject very short unigrams or phrases containing only 1-char tokens
                if n == 1 and len(k_slice[0]) < min_token_len:
                    continue
                if any(len(tok) < 1 for tok in k_slice):
                    continue
                # Reject phrases made exclusively of numbers/stopwords
                if all(tok in stopwords or _is_numeric_token(tok) for tok in k_slice):
                    continue

                key = " ".join(k_slice)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(" ".join(d_slice))

    return candidates


def _token_overlap_is_redundant(
    cand_tokens: list[str],
    kept_tokens: list[str],
    overlap_threshold: float,
) -> bool:
    """Return True if candidate and an already-kept phrase overlap too heavily."""
    cand_set = set(cand_tokens)
    kept_set = set(kept_tokens)

    # Exact duplicate or token subset/superset containment (e.g., "ቬጋሱ" inside "የላስ ቬጋሱ")
    if cand_set.issubset(kept_set) or kept_set.issubset(cand_set):
        return True

    # Jaccard overlap check for near-duplicate phrases (e.g., "የምርመራ ቢሮ ኤፍ" vs "ምርመራ ቢሮ ኤፍ")
    union_size = len(cand_set | kept_set)
    if union_size == 0:
        return True
    jaccard = len(cand_set & kept_set) / union_size
    return jaccard >= overlap_threshold


def filter_overlapping_keyphrases(
    ranked_candidates: Sequence[tuple[str, float]],
    top_k: int = 8,
    use_homophone_norm: bool = False,
    overlap_threshold: float = 0.6,
) -> list[dict[str, object]]:
    """Select top-k unique, non-overlapping keyphrases from score-ranked candidates.

    Assumes ``ranked_candidates`` is already ordered from highest to lowest score.
    """
    if top_k <= 0:
        return []

    selected: list[dict[str, object]] = []
    kept_token_lists: list[list[str]] = []
    seen_keys: set[str] = set()

    for phrase, score in ranked_candidates:
        canonical = clean_text(phrase, use_homophone_norm=use_homophone_norm)
        if not canonical or canonical in seen_keys:
            continue
        cand_tokens = canonical.split()
        if any(
            _token_overlap_is_redundant(cand_tokens, kept, overlap_threshold)
            for kept in kept_token_lists
        ):
            continue

        seen_keys.add(canonical)
        kept_token_lists.append(cand_tokens)
        selected.append({"phrase": phrase, "score": round(float(score), 4)})
        if len(selected) >= top_k:
            break

    return selected
