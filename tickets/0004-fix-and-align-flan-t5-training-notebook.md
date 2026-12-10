# Fix and Align Flan-T5-small Training Notebook with Unified Dataset

## Summary
Bring the Flan-T5-small bi-directional training notebook (`notebook4190780675 (1).ipynb`) into the repository (or update an aligned version) to resolve the training crashes, tokenizer/vocab mismatches, and underfitting observed in the initial run, and wire it directly to the unified bi-directional dataset exported by Tickets 0002 and 0003.

## Requirements
- Fix `Stage 1` frozen-backbone embedding warmup (`Seq2SeqTrainingArguments` `warmup_ratio` `TypeError` -> `warmup_steps`) and ensure `shared` / `lm_head` weight handling is consistent.
- Align SentencePiece (`spiece.model`) vocabulary extension with the actual training corpus: prune/filter added tokens to words meeting minimum corpus frequency, support punctuation/cmavo boundaries (e.g. `.lojban.`), and include frequent verified `lujvo` (or clean `rafsi` segmentation).
- Load the unified bi-directional dataset (`train` / `validation` / `test` Parquet or JSONL exported in Tickets 0002–0003), increase `max_length` to match the corpus token cap (e.g., 256), and separate lexical-glossing task prompts from full-sentence translation prompts if included.
- Tune `Stage 2` full fine-tuning hyperparameters (`learning_rate`, `lr_scheduler_type`, `label_smoothing_factor`, `epochs`, `fp16=False` / `bf16` if supported) for `Flan-T5-small` (80M).
- Add structured evaluation reporting `chrF++` and `camxes.js` pass rate broken down by direction (`en2jbo` vs. `jbo2en`) and curriculum tier (everyday vs. Stage 3 reasoning), alongside live round-trip sanity checks.

## Verification & Acceptance Criteria
- [ ] Training notebook loads the unified dataset splits cleanly and passes a local/dry-run smoke check on tokenizer round-trip, preprocessing, and `Seq2SeqTrainingArguments` initialization.
- [ ] `Stage 1` embedding warmup and `Stage 2` full fine-tuning run without errors (no `TypeError` or shape/truncation bugs).
- [ ] Evaluation cell computes per-direction (`en2jbo`, `jbo2en`) and per-tier `chrF++` and `camxes.js` pass rates cleanly.

---
### Clarification Log
- **Agent:**
  1. Repo location & filename: What should we name the aligned T5 training notebook in this repo?
  2. Target compute & model size: Stick with `google/flan-t5-small` (80M) on Kaggle GPU and run a tiny local CPU smoke-test here?
  3. Data loading in Kaggle: Load via HuggingFace Dataset repo, Kaggle Dataset upload, or GitHub/local Parquet files?
- **User:**
  1. `Train_Flan_T5_Lojban.ipynb` at the repo root (matching `Notebook.ipynb`).
  2. Stick with `google/flan-t5-small` (80M) targeting Kaggle GPU (T4/P100); run a tiny local CPU smoke-test (1–2 batches verifying tokenizer resize, collator, forward/backward pass, and `Trainer` setup) and leave full multi-epoch training for Kaggle.
  3. Load from our HuggingFace Dataset repo via `datasets.load_dataset(...)` as the primary path, with a clean config toggle/fallback to load local Parquet files (`data/unified/` or `/kaggle/input/...`).
