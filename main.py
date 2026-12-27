"""Entry point for the Amharic News Summarization and Keyphrase Extraction pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from keyphrases.tfidf import run_ngram_experiments
from utils.loader import audit_split, load_all_splits
from utils.preprocessor import clean_dataset
from utils.stats import check_cross_split_overlap, compute_split_stats

REPO_ROOT = Path(__file__).resolve().parent


def run_stats() -> None:
    """Audit and print length/quality statistics for all official XL-Sum splits."""
    print("=== Raw JSONL Quality Audit ===")
    for split in ("train", "val", "test"):
        audit = audit_split(split)
        print(f"{split:>5}: {audit}")

    print("\n=== Loading Official Splits ===")
    raw_splits = load_all_splits()
    cleaned_splits = {name: clean_dataset(docs) for name, docs in raw_splits.items()}

    print("\n=== Cross-Split Overlap ===")
    for pair, counts in check_cross_split_overlap(cleaned_splits).items():
        print(f"{pair:>10}: {counts}")

    print("\n=== Split Length Statistics ===")
    for split, docs in cleaned_splits.items():
        stats = compute_split_stats(docs)
        print(f"\n[{split}] ({stats['num_articles']} articles)")
        print(f"  Article words     : {stats['article_words']}")
        print(f"  Summary words     : {stats['summary_words']}")
        print(f"  Article sentences : {stats['article_sentences']}")
        print(f"  Article chars     : {stats['article_chars']}")
        print(f"  Summary chars     : {stats['summary_chars']}")
        print(f"  Compression ratio : {stats['avg_compression_ratio']}")


def export_annotation_sample(n: int = 30, out_path: Path | None = None) -> Path:
    """Export a stratified-by-length sample from the test split for manual keyphrase annotation."""
    splits = load_all_splits(verbose=False)
    test_docs = clean_dataset(splits["test"])

    # Sort deterministically by (article word count, id) and pick evenly spaced indices
    ordered = sorted(test_docs, key=lambda d: (len(d["text"].split()), d["id"]))
    step = len(ordered) / n
    selected = [ordered[int(i * step)] for i in range(n)]

    target = out_path or (REPO_ROOT / "annotations" / "keyphrase_annotation_template.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for doc in selected:
            record = {
                "id": doc["id"],
                "url": doc["url"],
                "title": doc["title"],
                "text": doc["text"],
                "reference_summary": doc["summary"],
                "gold_keyphrases": [],
                "annotator_notes": "",
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Exported {len(selected)} stratified test articles to {target}")
    return target

def run_tfidf():
    """ TF-IDF vocabulary, matrix, and n-gram experiments on XL-Sum."""
    splits = load_all_splits()
    train_docs = clean_dataset(splits["train"])
    val_docs = clean_dataset(splits["val"])
    train_texts = [d["text"] for d in train_docs]
    val_texts = [d["text"] for d in val_docs]

    report = run_ngram_experiments(train_texts=train_texts, val_texts=val_texts)

    print("\n=== TF-IDF N-Gram Experiments (fit on train, transform val) ===")
    for label, entry in report.items():
        vocab = entry["vocab"]
        train_m = entry["train_matrix"]
        val_m = entry.get("val_matrix", {})
        print(f"\n[{label}]")
        print(f"  Vocab size        : {vocab['vocab_size']:,} ({vocab['ngram_counts']})")
        print(
            f"  Train matrix      : shape={train_m['shape']}, nnz={train_m['non_zero_entries']:,}, "
            f"sparsity={train_m['sparsity_pct']}%, avg_nnz/doc={train_m['avg_nonzero_terms_per_doc']}, "
            f"mem={train_m['sparse_memory_mb']} MB (dense~{train_m['equivalent_dense_memory_gb']} GB)"
        )
        if val_m:
            print(
                f"  Val matrix        : shape={val_m['shape']}, nnz={val_m['non_zero_entries']:,}, "
                f"avg_nnz/doc={val_m['avg_nonzero_terms_per_doc']}"
            )
        common = ", ".join(f"{x['term']}({x['idf']})" for x in vocab["lowest_idf_most_common"][:6])
        rare = ", ".join(f"{x['term']}({x['idf']})" for x in vocab["highest_idf_rarest"][:4])
        top_doc = ", ".join(f"{x['term']}({x['score']})" for x in entry["sample_doc_top_terms"][:6])
        print(f"  Lowest IDF (freq) : {common}")
        print(f"  Highest IDF (rare): {rare}")
        print(f"  Sample val doc    : {top_doc}")



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Amharic News Summarization & Keyphrase Extraction Pipeline"
    )
    parser.add_argument(
        "--stage",
        choices=["stats", "sample-annotations", "tfidf-inspect"],
        default="stats",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=30,
        help="Number of test articles to export for manual keyphrase annotation.",
    )
    args = parser.parse_args()

    if args.stage == "stats":
        run_stats()
    elif args.stage == "sample-annotations":
        export_annotation_sample(n=args.num_samples)
    elif args.stage == "tfidf-inspect":
        run_tfidf()


if __name__ == "__main__":
    main()
