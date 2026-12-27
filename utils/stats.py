"""Dataset statistics and quality summary helpers."""

from __future__ import annotations

import math
from statistics import median

from utils.preprocessor import segment_sentences, tokenize_words


def total_word_count(dataset: list[dict[str, str]]) -> list[int]:
    """Return [total_article_words, total_summary_words] for backward compatibility."""
    article_word_cnt = 0
    summary_word_cnt = 0
    for data in dataset:
        article_word_cnt += len(tokenize_words(data["text"]))
        summary_word_cnt += len(tokenize_words(data["summary"]))
    return [article_word_cnt, summary_word_cnt]


def avg_word_count(total_article_word: int, total_summary_word: int, size: int) -> list[int]:
    """Return integer average word counts for backward compatibility."""
    if size == 0:
        return [0, 0]
    return [total_article_word // size, total_summary_word // size]


def _percentile(sorted_values: list[int], pct: float) -> int:
    if not sorted_values:
        return 0
    idx = min(len(sorted_values) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_values)) - 1))
    return sorted_values[idx]


def _summarize_lengths(values: list[int]) -> dict[str, int | float]:
    if not values:
        return {"total": 0, "mean": 0.0, "median": 0.0, "min": 0, "p90": 0, "max": 0}
    ordered = sorted(values)
    return {
        "total": sum(ordered),
        "mean": round(sum(ordered) / len(ordered), 2),
        "median": round(float(median(ordered)), 2),
        "min": ordered[0],
        "p90": _percentile(ordered, 90),
        "max": ordered[-1],
    }


def compute_split_stats(dataset: list[dict[str, str]]) -> dict[str, object]:
    """Compute article/summary word, character, sentence, and compression statistics."""
    article_words: list[int] = []
    summary_words: list[int] = []
    article_chars: list[int] = []
    summary_chars: list[int] = []
    article_sents: list[int] = []
    ratios: list[float] = []

    for doc in dataset:
        a_tokens = tokenize_words(doc["text"])
        s_tokens = tokenize_words(doc["summary"])
        article_words.append(len(a_tokens))
        summary_words.append(len(s_tokens))
        article_chars.append(len(doc["text"]))
        summary_chars.append(len(doc["summary"]))
        article_sents.append(len(segment_sentences(doc["text"])))
        if a_tokens:
            ratios.append(len(s_tokens) / len(a_tokens))

    return {
        "num_articles": len(dataset),
        "article_words": _summarize_lengths(article_words),
        "summary_words": _summarize_lengths(summary_words),
        "article_chars": _summarize_lengths(article_chars),
        "summary_chars": _summarize_lengths(summary_chars),
        "article_sentences": _summarize_lengths(article_sents),
        "avg_compression_ratio": round(sum(ratios) / len(ratios), 4) if ratios else 0.0,
    }


def check_cross_split_overlap(
    splits: dict[str, list[dict[str, str]]],
) -> dict[str, dict[str, int]]:
    """Check ID and raw-text overlap across dataset splits."""
    names = list(splits.keys())
    report: dict[str, dict[str, int]] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ids_a = {d["id"] for d in splits[a]}
            ids_b = {d["id"] for d in splits[b]}
            txt_a = {d["text"].strip() for d in splits[a]}
            txt_b = {d["text"].strip() for d in splits[b]}
            report[f"{a}-{b}"] = {
                "id_overlap": len(ids_a & ids_b),
                "text_overlap": len(txt_a & txt_b),
            }
    return report
