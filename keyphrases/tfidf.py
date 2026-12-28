"""Reusable TF-IDF vectorization and inspection utilities (Phase 2).

Keyphrase extraction (Phase 3) will build directly on top of ``ArticleVectorizer``.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from keyphrases.candidates import filter_overlapping_keyphrases, generate_candidates
from utils.preprocessor import clean_text
from utils.stopwords import get_stopwords


def _clean_raw(text: str) -> str:
    return clean_text(text, use_homophone_norm=False)


def _clean_homophone_norm(text: str) -> str:
    return clean_text(text, use_homophone_norm=True)


def _whitespace_tokenize(text: str) -> list[str]:
    return text.split() if text else []


class ArticleVectorizer:
    """Reusable TF-IDF vectorizer wrapper.

    Design notes:
    - Uses ``preprocessor`` to clean text once (Ethiopic/general punctuation removal +
      optional homophone folding) and ``tokenizer=_whitespace_tokenize`` to avoid
      double cleaning and suppress sklearn's ``token_pattern`` warning.
    - Sets ``lowercase=False`` because Amharic Fidel is unicameral.
    - Fit ONLY on the training split; call ``transform()`` on val/test/sentences to
      avoid data leakage.
    """

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 1),
        min_df: int | float = 2,
        max_df: int | float = 0.95,
        max_features: int | None = None,
        use_stopwords: bool = True,
        use_homophone_norm: bool = False,
        sublinear_tf: bool = True,
        norm: str | None = "l2",
    ) -> None:
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.max_features = max_features
        self.use_stopwords = use_stopwords
        self.use_homophone_norm = use_homophone_norm
        self.sublinear_tf = sublinear_tf
        self.norm = norm

        stop_words = sorted(get_stopwords(use_homophone_norm)) if use_stopwords else None
        preprocessor = _clean_homophone_norm if use_homophone_norm else _clean_raw

        self.vectorizer = TfidfVectorizer(
            preprocessor=preprocessor,
            tokenizer=_whitespace_tokenize,
            token_pattern=None,
            lowercase=False,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            max_features=max_features,
            stop_words=stop_words,
            sublinear_tf=sublinear_tf,
            norm=norm,
            smooth_idf=True,
            dtype=np.float64,
        )
        self._is_fitted = False

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("ArticleVectorizer must be fitted before calling this method.")

    def fit(self, documents: Sequence[str]) -> ArticleVectorizer:
        """Learn vocabulary and IDF weights from a training corpus."""
        self.vectorizer.fit(documents)
        self._is_fitted = True
        return self

    def fit_transform(self, documents: Sequence[str]) -> csr_matrix:
        """Fit on documents and return their sparse TF-IDF document-term matrix."""
        matrix = self.vectorizer.fit_transform(documents)
        self._is_fitted = True
        return matrix

    def transform(self, documents: Sequence[str]) -> csr_matrix:
        """Transform unseen documents or sentences using the fitted vocabulary & IDF."""
        self._require_fitted()
        return self.vectorizer.transform(documents)

    def get_feature_names(self) -> np.ndarray:
        """Return ordered vocabulary feature names (unigrams/n-grams)."""
        self._require_fitted()
        return self.vectorizer.get_feature_names_out()

    def get_idf_map(self) -> dict[str, float]:
        """Return a mapping from feature name to its learned IDF weight."""
        self._require_fitted()
        names = self.vectorizer.get_feature_names_out()
        idfs = self.vectorizer.idf_
        return {str(name): float(idf) for name, idf in zip(names, idfs)}

    def inspect_vocabulary(self, top_n: int = 15) -> dict[str, object]:
        """Summarize vocabulary size, n-gram breakdown, and lowest/highest IDF terms."""
        self._require_fitted()
        names = self.vectorizer.get_feature_names_out()
        idfs = self.vectorizer.idf_

        ngram_counts: dict[str, int] = {}
        for name in names:
            k = len(str(name).split())
            label = f"{k}-gram"
            ngram_counts[label] = ngram_counts.get(label, 0) + 1

        order = np.argsort(idfs)
        lowest_idf = [
            {"term": str(names[i]), "idf": round(float(idfs[i]), 4)}
            for i in order[:top_n]
        ]
        highest_idf = [
            {"term": str(names[i]), "idf": round(float(idfs[i]), 4)}
            for i in order[-top_n:][::-1]
        ]

        return {
            "vocab_size": int(len(names)),
            "ngram_counts": dict(sorted(ngram_counts.items())),
            "lowest_idf_most_common": lowest_idf,
            "highest_idf_rarest": highest_idf,
        }

    def inspect_matrix(self, matrix: csr_matrix) -> dict[str, object]:
        """Inspect shape, sparsity, average active terms/doc, and sparse memory footprint."""
        n_docs, n_terms = matrix.shape
        total_cells = n_docs * n_terms
        nnz = int(matrix.nnz)
        density = (nnz / total_cells) if total_cells else 0.0
        sparsity = 1.0 - density
        avg_nnz_per_doc = (nnz / n_docs) if n_docs else 0.0

        sparse_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        dense_bytes = total_cells * matrix.dtype.itemsize

        return {
            "shape": [int(n_docs), int(n_terms)],
            "dtype": str(matrix.dtype),
            "non_zero_entries": nnz,
            "total_cells": int(total_cells),
            "density": round(density, 6),
            "sparsity_pct": round(sparsity * 100.0, 4),
            "avg_nonzero_terms_per_doc": round(avg_nnz_per_doc, 2),
            "sparse_memory_mb": round(sparse_bytes / (1024 * 1024), 2),
            "equivalent_dense_memory_gb": round(dense_bytes / (1024**3), 2),
        }

    def top_terms_for_document(self, text: str, top_n: int = 10) -> list[tuple[str, float]]:
        """Return the top-weighted TF-IDF features for a single document."""
        self._require_fitted()
        vec = self.transform([text])
        if vec.nnz == 0:
            return []
        row_data = vec.data
        row_indices = vec.indices
        names = self.vectorizer.get_feature_names_out()
        top_order = np.argsort(row_data)[::-1][:top_n]
        return [
            (str(names[row_indices[i]]), round(float(row_data[i]), 4))
            for i in top_order
        ]

    def get_config(self) -> dict[str, object]:
        """Return serializable vectorizer configuration."""
        return {
            "ngram_range": list(self.ngram_range),
            "min_df": self.min_df,
            "max_df": self.max_df,
            "max_features": self.max_features,
            "use_stopwords": self.use_stopwords,
            "use_homophone_norm": self.use_homophone_norm,
            "sublinear_tf": self.sublinear_tf,
            "norm": self.norm,
        }

    def save(self, path: Path | str) -> Path:
        """Persist a fitted vectorizer to disk with pickle."""
        self._require_fitted()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            pickle.dump(self, f)
        return target

    @classmethod
    def load(cls, path: Path | str) -> ArticleVectorizer:
        """Load a previously saved ``ArticleVectorizer`` from disk."""
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ArticleVectorizer in {path}, got {type(obj).__name__}.")
        return obj


def fit_tfidf_vectorizer(
    documents: Sequence[str],
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int | float = 2,
    max_df: int | float = 0.95,
    max_features: int | None = None,
    use_stopwords: bool = True,
    use_homophone_norm: bool = False,
    sublinear_tf: bool = True,
) -> tuple[ArticleVectorizer, csr_matrix]:
    """Reusable helper to fit an ``ArticleVectorizer`` and transform training documents."""
    vec = ArticleVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        use_stopwords=use_stopwords,
        use_homophone_norm=use_homophone_norm,
        sublinear_tf=sublinear_tf,
    )
    matrix = vec.fit_transform(documents)
    return vec, matrix


def transform_texts(vectorizer: ArticleVectorizer, documents: Sequence[str]) -> csr_matrix:
    """Reusable helper to transform new documents or sentences with a fitted vectorizer."""
    return vectorizer.transform(documents)


def run_ngram_experiments(
    train_texts: Sequence[str],
    val_texts: Sequence[str] | None = None,
    min_df: int = 2,
    max_df: float = 0.95,
) -> dict[str, object]:
    """Run Phase 2 TF-IDF experiments comparing unigram, bigram, trigram, and homophone norm."""
    configs = [
        ("unigram_1_1", (1, 1), False),
        ("bigram_1_2", (1, 2), False),
        ("trigram_1_3", (1, 3), False),
        ("unigram_1_1_homophone_norm", (1, 1), True),
        ("trigram_1_3_homophone_norm", (1, 3), True),
    ]

    sample_text = val_texts[0] if val_texts else train_texts[0]
    results: dict[str, object] = {}

    for label, ngram_range, use_hnorm in configs:
        vec, train_mat = fit_tfidf_vectorizer(
            train_texts,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            use_stopwords=True,
            use_homophone_norm=use_hnorm,
            sublinear_tf=True,
        )
        entry: dict[str, object] = {
            "config": vec.get_config(),
            "vocab": vec.inspect_vocabulary(top_n=10),
            "train_matrix": vec.inspect_matrix(train_mat),
            "sample_doc_top_terms": [
                {"term": term, "score": score}
                for term, score in vec.top_terms_for_document(sample_text, top_n=10)
            ],
        }
        if val_texts is not None:
            val_mat = transform_texts(vec, val_texts)
            entry["val_matrix"] = vec.inspect_matrix(val_mat)
        results[label] = entry

    return results


class TfIdf_KeyphraseExtractor:
    """Phase 3 TF-IDF keyphrase extractor using sentence-bounded candidates.

    Workflow:
    1. Generate clean, contiguous, sentence-bounded 1–3 gram candidates.
    2. Score candidates with a fitted ``ArticleVectorizer`` (exact n-gram TF-IDF
       weight from the article's sparse vector).
    3. Rank candidates descending by importance (deterministic tie-break).
    4. Filter duplicates, subset/superset containment, and high-Jaccard overlaps.
    5. Return the top ``top_k`` (5–10) keyphrases.
    """

    def __init__(
        self,
        vectorizer: ArticleVectorizer,
        ngram_range: tuple[int, int] | None = None,
        use_stopwords: bool = True,
        min_token_len: int = 2,
    ) -> None:
        if not vectorizer._is_fitted:
            raise RuntimeError("Pass a fitted ArticleVectorizer to TfIdf_KeyphraseExtractor.")
        self.vectorizer = vectorizer
        self.ngram_range = ngram_range or vectorizer.ngram_range
        self.use_stopwords = use_stopwords
        self.use_homophone_norm = vectorizer.use_homophone_norm
        self.min_token_len = min_token_len
        # Cache feature names once (calling get_feature_names_out() per doc is very slow on large n-gram vocabs).
        self._feature_names = vectorizer.get_feature_names()

    def _score_map_from_row(self, indices: np.ndarray, data: np.ndarray) -> dict[str, float]:
        """Build {feature_name: tfidf_score} from a single sparse CSR row."""
        if len(indices) == 0:
            return {}
        names = self._feature_names
        return {str(names[idx]): float(score) for idx, score in zip(indices, data)}

    def _document_score_map(self, text: str) -> dict[str, float]:
        """Return {feature_name: tfidf_score} for all non-zero features in ``text``."""
        vec = self.vectorizer.transform([text])
        return self._score_map_from_row(vec.indices, vec.data)

    def _rank_candidates(
        self,
        text: str,
        score_map: dict[str, float],
        score_mode: str = "tfidf",
    ) -> list[tuple[str, float]]:
        """Generate sentence-bounded candidates and rank them using a precomputed score map."""
        if score_mode not in ("tfidf", "hybrid"):
            raise ValueError(f"Unknown score_mode {score_mode!r}. Expected 'tfidf' or 'hybrid'.")

        candidates = generate_candidates(
            text,
            ngram_range=self.ngram_range,
            use_stopwords=self.use_stopwords,
            use_homophone_norm=self.use_homophone_norm,
            min_token_len=self.min_token_len,
        )
        scored: list[tuple[str, float]] = []

        for phrase in candidates:
            key = clean_text(phrase, use_homophone_norm=self.use_homophone_norm)
            score = score_map.get(key, 0.0)
            if score == 0.0 and score_mode == "hybrid" and " " in key:
                token_scores = [score_map.get(tok, 0.0) for tok in key.split()]
                nonzero = [s for s in token_scores if s > 0.0]
                if nonzero:
                    score = sum(nonzero) / len(token_scores)
            if score > 0.0:
                scored.append((phrase, score))

        # Sort by score desc; tie-break by word count desc (prefer richer phrases), then text
        scored.sort(key=lambda item: (-item[1], -len(item[0].split()), item[0]))
        return scored

    def generate_and_score(
        self,
        text: str,
        score_mode: str = "tfidf",
    ) -> list[tuple[str, float]]:
        """Generate candidate phrases and return them ranked by TF-IDF score."""
        score_map = self._document_score_map(text)
        return self._rank_candidates(text, score_map, score_mode=score_mode)

    def extract(
        self,
        text: str,
        top_k: int = 8,
        overlap_threshold: float = 0.6,
        score_mode: str = "tfidf",
    ) -> list[dict[str, object]]:
        """Extract top-k unique, non-overlapping keyphrases for one article."""
        ranked = self.generate_and_score(text, score_mode=score_mode)
        return filter_overlapping_keyphrases(
            ranked,
            top_k=top_k,
            use_homophone_norm=self.use_homophone_norm,
            overlap_threshold=overlap_threshold,
        )

    def extract_batch(
        self,
        documents: Sequence[dict[str, str]],
        top_k: int = 8,
        overlap_threshold: float = 0.6,
        score_mode: str = "tfidf",
        model_name: str = "tfidf",
    ) -> list[dict[str, object]]:
        """Extract keyphrases for a list of article dicts using a single vectorized pass."""
        config = {
            **self.vectorizer.get_config(),
            "top_k": top_k,
            "overlap_threshold": overlap_threshold,
            "score_mode": score_mode,
        }
        matrix = self.vectorizer.transform([doc["text"] for doc in documents])
        records: list[dict[str, object]] = []
        for i, doc in enumerate(documents):
            start, end = matrix.indptr[i], matrix.indptr[i + 1]
            score_map = self._score_map_from_row(matrix.indices[start:end], matrix.data[start:end])
            ranked = self._rank_candidates(doc["text"], score_map, score_mode=score_mode)
            keyphrases = filter_overlapping_keyphrases(
                ranked,
                top_k=top_k,
                use_homophone_norm=self.use_homophone_norm,
                overlap_threshold=overlap_threshold,
            )
            records.append(
                {
                    "id": doc["id"],
                    "model": model_name,
                    "config": config,
                    "keyphrases": keyphrases,
                }
            )
        return records


def save_keyphrases_jsonl(records: Sequence[dict[str, object]], path: Path | str) -> Path:
    """Save standardized keyphrase prediction records to JSONL (UTF-8, readable Fidel)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target
