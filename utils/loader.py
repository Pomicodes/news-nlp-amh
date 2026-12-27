"""JSONL dataset loader for the official Amharic XL-Sum splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

SplitName = Literal["train", "val", "test"]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "datasets"
REQUIRED_FIELDS = ("id", "url", "title", "summary", "text")

SPLIT_FILES: dict[SplitName, str] = {
    "train": "amharic_train.jsonl",
    "val": "amharic_val.jsonl",
    "test": "amharic_test.jsonl",
}


def get_split_path(split: SplitName, dataset_dir: Path | str | None = None) -> Path:
    """Return the path to an official XL-Sum Amharic JSONL split."""
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown split {split!r}. Expected one of {tuple(SPLIT_FILES)}.")
    base_dir = Path(dataset_dir) if dataset_dir is not None else DEFAULT_DATASET_DIR
    return base_dir / SPLIT_FILES[split]


def load_data(
    split: SplitName = "train",
    dataset_dir: Path | str | None = None,
    verbose: bool = True,
) -> list[dict[str, str]]:
    """Load an data split while preserving raw text and metadata.

    """
    path = get_split_path(split, dataset_dir)
    documents: list[dict[str, str]] = []
    malformed_lines = 0
    missing_fields = 0

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw_line = line.strip()
            if not raw_line:
                continue
            try:
                data = json.loads(raw_line)
            except json.JSONDecodeError:
                malformed_lines += 1
                continue

            if not all(field in data for field in REQUIRED_FIELDS):
                missing_fields += 1
                continue

            documents.append(
                {
                    "id": str(data["id"]),
                    "url": str(data["url"]),
                    "title": str(data["title"]),
                    "summary": str(data["summary"]),
                    "text": str(data["text"]),
                }
            )

    if verbose:
        extra = ""
        if malformed_lines or missing_fields:
            extra = f" (skipped {malformed_lines} malformed, {missing_fields} missing fields)"
        print(f"Loaded {len(documents)} documents from {split} ({path.name}){extra}")
    return documents


def load_all_splits(
    dataset_dir: Path | str | None = None,
    verbose: bool = True,
) -> dict[SplitName, list[dict[str, str]]]:
    """Load train, val, and test splits into a dictionary."""
    return {
        split: load_data(split=split, dataset_dir=dataset_dir, verbose=verbose)
        for split in ("train", "val", "test")
    }


def audit_split(split: SplitName, dataset_dir: Path | str | None = None) -> dict[str, int]:
    """Inspect a raw JSONL split for malformed, missing, empty, or duplicate records."""
    path = get_split_path(split, dataset_dir)
    total_lines = 0
    malformed = 0
    missing_fields = 0
    empty_text = 0
    empty_summary = 0
    duplicate_ids = 0
    duplicate_pairs = 0
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw_line = line.strip()
            if not raw_line:
                continue
            total_lines += 1
            try:
                data = json.loads(raw_line)
            except json.JSONDecodeError:
                malformed += 1
                continue

            if not all(field in data for field in REQUIRED_FIELDS):
                missing_fields += 1
                continue

            doc_id = str(data["id"]).strip()
            text = str(data["text"]).strip() if data["text"] is not None else ""
            summary = str(data["summary"]).strip() if data["summary"] is not None else ""

            if not text:
                empty_text += 1
            if not summary:
                empty_summary += 1
            if doc_id in seen_ids:
                duplicate_ids += 1
            else:
                seen_ids.add(doc_id)

            pair = (text, summary)
            if pair in seen_pairs:
                duplicate_pairs += 1
            else:
                seen_pairs.add(pair)

    return {
        "total_records": total_lines,
        "malformed_json": malformed,
        "missing_fields": missing_fields,
        "empty_text": empty_text,
        "empty_summary": empty_summary,
        "duplicate_ids": duplicate_ids,
        "duplicate_pairs": duplicate_pairs,
    }
