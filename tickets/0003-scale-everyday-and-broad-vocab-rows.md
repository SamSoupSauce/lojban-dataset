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
