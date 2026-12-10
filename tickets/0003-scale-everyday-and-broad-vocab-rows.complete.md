# Scale Everyday & Broad-Vocabulary Synthetic Rows for Bi-Directional T5

## Summary
Bridge the domain and vocabulary coverage gap identified in `audit_report.md` (currently only 122 unique `gismu` and 100% logic/math/coding in Stage 3/4) and `notebook4190780675` (3,115 added Lojban tokens starved of examples). Generate validated everyday/conversational (`tier_0` / `tier_1`) and diverse Stage 3/4 synthetic pairs targeting under-represented `gismu`, `cmavo`, and `lujvo` so every active vocabulary token has sufficient context in both directions for `google/flan-t5-small`.

## Requirements
- Use the vocabulary coverage gap report from Ticket 0002 to target under-represented `gismu`, `cmavo`, and core `lujvo` (minimum occurrence threshold per active word).
- Generate balanced synthetic batches across:
  - Everyday concrete/conversational sentences (`tier_0_lexical` / `tier_1_simple`) covering common nouns, verbs, tenses, spatial/temporal relations, and simple questions/commands.
  - Broad-vocabulary Stage 3/4 reasoning sentences (`logic`, `math`, `coding`) expanding well beyond the current 122 `gismu`.
- Pass every generated row through the `Notebook.ipynb` deterministic pipeline (schema check, Flan-T5 token budget, `camxes.js` syntax validation, exact + 3-gram Jaccard dedupe against all existing Stage 1/2/3/4 rows).
- Re-export the unified, leak-proof bi-directional train/validation/test splits and update `audit_report.md`.

## Verification & Acceptance Criteria
- [ ] Every generated row passes `camxes.js` (`100.0%`) and dedupe checks with zero overlap against validation/test splits.
- [ ] Active `gismu` / `cmavo` coverage meets the agreed minimum occurrences-per-token target and target total row count.
- [ ] Automated pipeline tests pass after scaling and re-exporting.

---
### Clarification Log
- **Agent:**
  1. Generation method: Generate synthetic batches directly (through deterministic validation + `camxes.js` + dedupe) or wire an external API client?
  2. Target scale & mix: Target ~45k–55k unique parallel pairs (~90k–110k bidirectional rows) across Stage 1/2 + everyday `tier_0`/`tier_1` + Stage 3/4?
  3. Token coverage vs. pruning: Aim for ≥10–15 occurrences per added `gismu`/`cmavo` and prune ultra-rare words, or keep all 3,115 tokens?
- **User:**
  1. Generate synthetic batches directly and pipe through `Notebook.ipynb`'s deterministic validation + `camxes.js` + dedupe gates; do not wire an external API client.
  2. Target 45k–55k unique parallel pairs (~90k–110k bidirectional rows) total across Stage 1/2, new everyday `tier_0`/`tier_1`, and Stage 3/4.
  3. Only add Lojban `gismu`/`cmavo` tokens to the T5 tokenizer if they appear ≥10–15 times in the training split; prune/skip ultra-rare words and standalone `rafsi` below that threshold.
- **User (Execution Spec):**
  - Pull exact list of `19` missing `gismu` and `219` low-count (`1..9`) `gismu` from `vocab_coverage_report.md`, plus high-utility everyday `cmavo` `< 10`.
  - Generate `12–15` diverse everyday sentences per missing `gismu` and enough rows to push the `219` low-count `gismu` over `>= 10` (`~2,500–3,500` targeted pairs), keeping gloss definitions strictly separate.
  - Generate another `~3,000–6,000` natural everyday English–Lojban conversational pairs (varying tense, attitudinals, questions, multi-clause sentences) to bring unique parallel pairs into the `46k–52k` window.
  - Validate via parallel `camxes.js`, dedupe against existing `42,893` pairs, re-export `data/unified/*.parquet`, and confirm `>= 98%` `gismu` coverage at `>= 10` occurrences before Ticket 0004.

---
### Completion Summary
- **Ticket:** 0003-scale-everyday-and-broad-vocab-rows
- **Branch:** `0003-scale-everyday-and-broad-vocab-rows`
- **Summary of Changes:**
  - Extracted the exact `19` missing (`0`-occurrence) and `219` low-count (`1..9`) `gismu` plus high-utility everyday `cmavo` below `10` from the Ticket 0002 train split and `data/cache/{gismu,cmavo}.txt`.
  - Generated `8,267` targeted gap-filling, `cmavo`-grounded, and natural everyday conversational English–Lojban candidate pairs, validated through parallel `camxes.js` (`99.88%` pass rate) and 3-gram Jaccard (`>= 0.85`) deduplication against all `42,893` existing pairs, yielding **`8,165` new clean unique pairs** (`2,875` `everyday_gapfill`, `5,290` `everyday_conversation`) saved to [english-to-lojban-everyday-5.jsonl](file:///C:/Users/samue/Projects/lojban-dataset/english-to-lojban-everyday-5.jsonl).
  - Updated [Notebook.ipynb](file:///C:/Users/samue/Projects/lojban-dataset/Notebook.ipynb) to ingest `english-to-lojban-everyday-5.jsonl` into `unify_and_dedupe_all_stages` and `run_unified_export_pipeline`, keeping lexical glosses strictly separated under `define Lojban word:` / `Lojban word for:`.
  - Re-ran the full [Notebook.ipynb](file:///C:/Users/samue/Projects/lojban-dataset/Notebook.ipynb) pipeline: **`51,058` unique parallel pairs** → `data/unified/train.parquet` (`100,938` rows), `validation.parquet` (`3,000` rows), `test.parquet` (`3,000` rows) = **`106,938` bi-directional rows** with zero train/val/test overlap.
  - Verified **`1,333 / 1,342` (`99.33%`) `gismu` coverage at `>= 10` occurrences** (`0` missing `gismu`), `496 / 1,069` `cmavo >= 10`, and `1,829` pruned active tokens (`386` frequent `lujvo >= 10`) in [vocab_coverage_report.md](file:///C:/Users/samue/Projects/lojban-dataset/vocab_coverage_report.md).
  - Added regression test `test_unify_includes_everyday_gapfill_rows` in [tests/test_notebook_pipeline.py](file:///C:/Users/samue/Projects/lojban-dataset/tests/test_notebook_pipeline.py).
- **Files Modified / Added:**
  - [english-to-lojban-everyday-5.jsonl](file:///C:/Users/samue/Projects/lojban-dataset/english-to-lojban-everyday-5.jsonl)
  - [Notebook.ipynb](file:///C:/Users/samue/Projects/lojban-dataset/Notebook.ipynb)
  - [vocab_coverage_report.md](file:///C:/Users/samue/Projects/lojban-dataset/vocab_coverage_report.md)
  - [tests/test_notebook_pipeline.py](file:///C:/Users/samue/Projects/lojban-dataset/tests/test_notebook_pipeline.py)
  - [tickets/0003-scale-everyday-and-broad-vocab-rows.complete.md](file:///C:/Users/samue/Projects/lojban-dataset/tickets/0003-scale-everyday-and-broad-vocab-rows.complete.md)
- **Verification Results:**
  - `.\.venv\Scripts\python.exe -m pytest -v tests/test_notebook_pipeline.py` → `9 passed in 3.96s`
  - Full `Notebook.ipynb` execution (`nbclient`) → `51,058` unique pairs, `100,938` train / `3,000` val / `3,000` test Parquet rows, `1,333/1,342` (`99.33%`) `gismu >= 10`, `0` zero-count `gismu`.
