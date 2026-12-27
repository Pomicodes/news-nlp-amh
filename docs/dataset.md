# Dataset Documentation: Amharic XL-Sum

## Source & Citation

- **Dataset**: Amharic subset of **XL-Sum** (BBC Amharic news article–summary pairs).
- **Repository / Hub**: `csebuetnlp/xlsum` (configuration: `amharic`).
- **Paper**: Hasan et al. (2021), *XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages*, Findings of ACL-IJCNLP 2021.
- **License / Usage Terms**: Distributed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** for non-commercial research and educational use (original article content sourced from BBC Amharic; please verify the latest terms on the official XL-Sum repository before redistribution).

## Fields & Handling Policy

Each JSONL record contains:

| Field | Role |
| :--- | :--- |
| `id` | Stable BBC article identifier (used to align predictions & manual annotations). |
| `url` | Original BBC Amharic URL (provenance only). |
| `title` | Headline metadata only. **Never used as a summary reference.** |
| `summary` | Human-written single-sentence news summary (reference target). |
| `text` | Full article body (input document). |

Original `text` and `summary` strings are always preserved untouched. Cleaned and homophone-normalized text are generated dynamically as new strings.

## Official Splits & Quality Audit

We use the official XL-Sum splits directly (no re-splitting of `amharic_train.jsonl`) to prevent leakage with pretrained XL-Sum checkpoints.

| Split | File | Records | Malformed | Missing | Empty | Dup IDs | Dup Pairs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | `datasets/amharic_train.jsonl` | 5,761 | 0 | 0 | 0 | 0 | 0 |
| `val` | `datasets/amharic_val.jsonl` | 719 | 0 | 0 | 0 | 0 | 0 |
| `test` | `datasets/amharic_test.jsonl` | 719 | 0 | 0 | 0 | 0 | 0 |

Cross-split overlap (`train-val`, `train-test`, `val-test`): **0** overlapping IDs and **0** overlapping article texts.

## Length Statistics (Measured with `utils/preprocessor.py`)

| Split | Article Words (mean / median / min / p90 / max) | Summary Words (mean / median / min / p90 / max) | Avg Sentences | Avg Compression |
| :--- | :--- | :--- | ---: | ---: |
| `train` | 435.12 / 324 / 28 / 865 / 3,836 | 20.36 / 19 / 2 / 30 / 95 | 29.13 | 0.0677 |
| `val` | 339.20 / 297 / 89 / 604 / 801 | 19.26 / 19 / 7 / 27 / 39 | 21.46 | 0.0694 |
| `test` | 325.11 / 288 / 77 / 570 / 779 | 18.68 / 18 / 7 / 26 / 37 | 20.71 | 0.0692 |

### Key Takeaways for Modeling

1. **Extreme compression (~6.9%)**: Reference summaries are ~19 words long (typically one concise sentence). Baseline extractive summarizers should test tight length constraints (e.g., 1–2 sentences / word budget) rather than blindly returning 3–5 sentences.
2. **Long articles exceed mT5's 512-token limit**: Train articles reach 3,836 words (p90: 865 words) and test articles reach 779 words (p90: 570 words), which motivates sentence-boundary chunking in Phase 6.
3. **Ethiopic punctuation found in BBC Amharic**: Aside from `።` (156,830), `፣` (24,800), and `፤` (24,796), the training set contains `፡` Ethiopic wordspace (14,117), guillemets `«»` (1,719), smart double quotes `“”` (1,717), smart single quotes `‘’` (513), and ellipsis `…` (474). All are handled in `clean_text()`.
4. **Significant homophone variation**: Training text mixes:
   - `ሀ/ሐ/ኀ`: 227,574 / 31,908 / 13,316
   - `ሠ/ሰ`: 39,537 / 505,142
   - `አ/ዐ`: 473,086 / 46,640 (`ዓ` alone: 28,116 vs `ኣ`: 228)
   - `ጸ/ፀ`: 26,307 / 20,422

   Homophone folding (`ሐ/ኀ→ሀ`, `ሠ→ሰ`, `ዐ→አ`, `ፀ→ጸ`, with 1st/4th-order `ሃ/ሓ/ኃ→ሀ` and `ኣ/ዓ→አ`, plus rare labialized `ሗ→ኋ`, `ሧ→ሷ`, `ፇ→ጿ`) is implemented strictly as an opt-in toggle (`use_homophone_norm=False` by default) so raw vs. normalized performance can be compared cleanly.

## Manual Annotation Sample

A deterministic, length-stratified sample of **30 test articles** has been exported to `annotations/keyphrase_annotation_template.jsonl` via `python main.py --stage sample-annotations`. Fill `gold_keyphrases` (5–10 phrases per article) ahead of Phase 7 evaluation.
