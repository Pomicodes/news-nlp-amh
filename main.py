"""Entry point for the Amharic News Summarization and Keyphrase Extraction pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from keyphrases.tfidf import (
    TfIdf_KeyphraseExtractor,
    fit_tfidf_vectorizer,
    run_ngram_experiments,
    save_keyphrases_jsonl,
)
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

def run_keyphrases_tfidf(top_k: int = 8) -> None:
    """Run Phase 3 TF-IDF keyphrase extraction (raw + homophone-norm ablation)."""
    splits = load_all_splits()
    train_docs = clean_dataset(splits["train"])
    test_docs = clean_dataset(splits["test"])
    train_texts = [d["text"] for d in train_docs]

    # Pick 5 diverse test articles by length (shortest, p25, median, p75, longest)
    ordered = sorted(test_docs, key=lambda d: (len(d["text"].split()), d["id"]))
    sample_indices = [0, len(ordered) // 4, len(ordered) // 2, (3 * len(ordered)) // 4, len(ordered) - 1]
    sample_ids = {ordered[i]["id"] for i in sample_indices}

    for use_hnorm, model_name, filename in (
        (False, "tfidf", "keyphrases_tfidf.jsonl"),
        (True, "tfidf_homophone_norm", "keyphrases_tfidf_hnorm.jsonl"),
    ):
        # Keep stopwords inside the vectorizer so contiguous n-grams are never stitched
        # across removed stopwords; generate_candidates(use_stopwords=True) enforces clean edges.
        vec, _ = fit_tfidf_vectorizer(
            train_texts,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            use_stopwords=False,
            use_homophone_norm=use_hnorm,
            sublinear_tf=True,
        )
        extractor = TfIdf_KeyphraseExtractor(
            vectorizer=vec,
            ngram_range=(1, 3),
            use_stopwords=True,
            min_token_len=2,
        )
        records = extractor.extract_batch(
            test_docs,
            top_k=top_k,
            overlap_threshold=0.6,
            score_mode="tfidf",
            model_name=model_name,
        )
        out_path = save_keyphrases_jsonl(records, REPO_ROOT / "outputs" / filename)

        counts = [len(r["keyphrases"]) for r in records]
        under_5 = sum(1 for c in counts if c < 5)
        avg_words = sum(
            len(kp["phrase"].split()) for r in records for kp in r["keyphrases"]
        ) / max(1, sum(counts))
        print(
            f"\n=== Phase 3 [{model_name}] ===\n"
            f"Saved {len(records)} records to {out_path}\n"
            f"Keyphrases/article: min={min(counts)}, max={max(counts)}, "
            f"avg={sum(counts)/len(counts):.2f}, under_5={under_5}, avg_words/phrase={avg_words:.2f}"
        )

        if not use_hnorm:
            print("\n--- Sample Extractions on 5 Diverse Test Articles ---")
        else:
            print("\n--- Homophone-Normalized Sample Extractions ---")
        rec_by_id = {r["id"]: r for r in records}
        for doc in ordered:
            if doc["id"] not in sample_ids:
                continue
            kps = ", ".join(f"{x['phrase']} ({x['score']})" for x in rec_by_id[doc["id"]]["keyphrases"])
            print(f"[{doc['id']} | {len(doc['text'].split())} words] {doc['title']}")
            print(f"  -> {kps}")

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Amharic News Summarization & Keyphrase Extraction Pipeline"
    )
    parser.add_argument(
        "--stage",
        choices=["stats", "sample-annotations", "tfidf-inspect", "keyphrases-tfidf"],
        default="stats",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=30,
        help="Number of test articles to export for manual keyphrase annotation.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of keyphrases to extract per article (recommended: 5–10).",
    )
    args = parser.parse_args()

    if args.stage == "stats":
        run_stats()
    elif args.stage == "sample-annotations":
        export_annotation_sample(n=args.num_samples)
    elif args.stage == "tfidf-inspect":
        run_tfidf()
    elif args.stage == "keyphrases-tfidf":
        run_keyphrases_tfidf(top_k=args.top_k)


if __name__ == "__main__":
    main()
