# Unify Existing Corpora, Filter Stage 1/2, and Export Bi-Directional T5 Splits

## Summary
Extend `Notebook.ipynb` so it no longer exports only `english-to-lojban-corpus-4.jsonl` (4,000 technical rows). Instead, unify and `camxes.js`-validate all existing Stage 3/4 sources (`english-to-lojban-corpus-4.jsonl`, `english-lojban-corupus-3.jsonl`, `stage3_candidates.jsonl` — ~9.2k deduplicated pairs), ingest and `camxes.js`-filter Stage 1/2 general corpora (`smuske/korpora`, `La-Lojban/phrases`), audit per-`gismu` / `cmavo` / `lujvo` frequency coverage, and export leak-proof bi-directional (`translate English to Lojban:` / `translate Lojban to English:`) train/validation/test splits for Flan-T5-small.

## Requirements
- Support loading and unifying multiple Stage 3/4 sources (`english-to-lojban-corpus-4.jsonl`, `english-lojban-corupus-3.jsonl`, `stage3_candidates.jsonl`) with schema validation, `camxes.js` syntax checking, and exact + 3-gram Jaccard (`>= 0.85`) deduplication.
- Enable `camxes.js`-validated Stage 1/2 ingestion (`smuske/korpora`, `La-Lojban/phrases`) and deduplicate across all tiers before splitting so zero pairs leak across train/validation/test.
- Generate a vocabulary coverage gap report showing occurrence counts per `gismu`, `cmavo`, and `lujvo` (identifying under-represented/zero-count words for Ticket 0003).
- Export unified bi-directional T5 training splits (`en2jbo` and `jbo2en` with consistent task prefixes, plus optional separate lexical-glossing task prefixes) in JSONL and Parquet / HuggingFace `DatasetDict` format, while preserving existing Stage 3 outputs/tests.

## Verification & Acceptance Criteria
- [ ] All unified rows pass schema, Flan-T5 token cap, and `camxes.js` (`100.0%` valid) checks.
- [ ] Zero overlap between train, validation, and test splits on normalized `en` and normalized `jbo` (across both directions).
- [ ] Unit tests in `tests/test_notebook_pipeline.py` cover multi-source unification, coverage gap reporting, and bi-directional export; full test suite passes.
- [ ] Updated `audit_report.md` and vocabulary coverage report are generated cleanly.

---
### Clarification Log
- **Agent:**
  1. Branch base: Merge `0001-extend-stage3-camxes-notebook` into `main` first and branch `0002` from `main`, or branch from `0001`?
  2. Stage 1/2 corpora: Download and `camxes.js`-filter `smuske/korpora` and `La-Lojban/phrases` locally?
  3. Lexical glosses: Exclude bare single-word glosses from `translate ...` prompts and route to distinct prefixes, or drop them?
  4. Export destination & git tracking: Where should unified Parquet/JSONL splits live, and should they be committed or `.gitignore`d for HuggingFace?
- **User:**
  1. Merge `0001-extend-stage3-camxes-notebook` into `main` first (once verified), then branch `0002` cleanly from `main`.
  2. Include both `smuske/korpora` (HF) and `La-Lojban/phrases` (GitHub); download and cache locally to `data/cache/` when online, read from cache when offline, and run both through `camxes.js` and strict deduplication.
  3. Keep lexical glosses, exclude bare single-word glosses from `translate English to Lojban:` / `translate Lojban to English:`, and route them to `define Lojban word:` and `Lojban word for:`.
  4. Export unified splits as Parquet (`data/unified/train.parquet`, `validation.parquet`, `test.parquet`), and add `data/unified/` and `data/cache/` to `.gitignore` for publishing to a HuggingFace Dataset repo.

---
### Completion Summary
- **Ticket:** 0002-unify-and-export-bidirectional-t5
- **Branch:** `0002-unify-and-export-bidirectional-t5`
- **Summary of Changes:**
  - Verified Ticket 0001 (`6/6` pytest cases passed), fast-forward merged `0001-extend-stage3-camxes-notebook` into `main`, pushed `main`, and branched `0002-unify-and-export-bidirectional-t5`.
  - Updated [.gitignore](file:///C:/Users/samue/Projects/lojban-dataset/.gitignore) to exclude `data/cache/` and `data/unified/`.
  - Extended [Notebook.ipynb](file:///C:/Users/samue/Projects/lojban-dataset/Notebook.ipynb) to:
    - Fast-path line-by-line JSONL loading in `load_jsonl_tolerant` (with `raw_decode` fallback) and parallelize `camxes_analyze_batch` across worker threads.
    - Download/cache `smuske/korpora`, `La-Lojban/phrases` (`dist/en2jb.tsv`), `gismu.txt`, and `cmavo.txt` under `data/cache/` with offline cache reuse (`validate_stage12_corpora` -> `39,281` `camxes.js`-validated Stage 1/2 pairs).
    - Unify all Stage 3/4 sources (`english-to-lojban-corpus-4.jsonl`, `english-lojban-corupus-3.jsonl`, `stage3_candidates.jsonl`) with unique sequential IDs, `camxes.js` validation (`8,011` clean pairs; `1,228` rejected; `299` deduped), and stratified `7,611` train / `400` eval split.
    - Unify & deduplicate Stage 3/4 + Stage 1/2 (`42,893` unique parallel pairs; `4,399` cross-stage duplicates removed), generate zero-overlap stratified splits (`train=39,895`, `validation=1,499`, `test=1,499` pairs), separate lexical glosses (`define Lojban word:` / `Lojban word for:`) from sentence translation (`translate English to Lojban:` / `translate Lojban to English:`), and export `data/unified/{train,validation,test}.parquet` (`84,612` / `2,998` / `2,998` rows) + `active_vocab.json`.
    - Generate [vocab_coverage_report.md](file:///C:/Users/samue/Projects/lojban-dataset/vocab_coverage_report.md) (`1,104/1,342` `gismu >= 10`, `219` low-count, `19` zero-count; `476/1,069` `cmavo >= 10`; `370` `lujvo >= 10`).
  - Added unit tests in [tests/test_notebook_pipeline.py](file:///C:/Users/samue/Projects/lojban-dataset/tests/test_notebook_pipeline.py) covering wordlist parsing, lexical/translation prompt separation, multi-stage dedupe, 3-way zero-overlap splitting, vocab coverage reporting, and Parquet export.
- **Files Modified / Added:**
  - [Notebook.ipynb](file:///C:/Users/samue/Projects/lojban-dataset/Notebook.ipynb)
  - [.gitignore](file:///C:/Users/samue/Projects/lojban-dataset/.gitignore)
  - [audit_report.md](file:///C:/Users/samue/Projects/lojban-dataset/audit_report.md)
  - [vocab_coverage_report.md](file:///C:/Users/samue/Projects/lojban-dataset/vocab_coverage_report.md)
  - [stage3_clean.jsonl](file:///C:/Users/samue/Projects/lojban-dataset/stage3_clean.jsonl)
  - [stage3_train.jsonl](file:///C:/Users/samue/Projects/lojban-dataset/stage3_train.jsonl)
  - [stage3_eval.jsonl](file:///C:/Users/samue/Projects/lojban-dataset/stage3_eval.jsonl)
  - [tests/test_notebook_pipeline.py](file:///C:/Users/samue/Projects/lojban-dataset/tests/test_notebook_pipeline.py)
  - [tickets/0002-unify-and-export-bidirectional-t5.complete.md](file:///C:/Users/samue/Projects/lojban-dataset/tickets/0002-unify-and-export-bidirectional-t5.complete.md)
- **Verification Results:**
  - `.\.venv\Scripts\python.exe -m pytest -v tests/test_notebook_pipeline.py` -> `8 passed in 2.27s`
  - Full `Notebook.ipynb` execution (`nbclient`) -> `8,011/8,011` (`100.0%`) Stage 3 `camxes.js` pass rate; `42,893` unique unified pairs -> `84,612` train / `2,998` val / `2,998` test Parquet rows with zero overlap verified.
