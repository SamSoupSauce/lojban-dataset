# Bidirectional Flan-T5-small v2 Fine-Tuning & Evaluation Pipeline

## Objective
Train and evaluate `google/flan-t5-small` (~80M parameters) on the unified, `camxes.js`-validated bidirectional English–Lojban Parquet dataset (`train` / `validation` / `test` splits), producing a reproducible training script/notebook, checkpoint artifacts, and a strict round-trip/grammaticality evaluation report.

## Context & Inputs
- **Upstream Dataset:** Bidirectional Parquet splits (`input_text`, `target_text`, `direction`, `tier`, `source`, `category`, `difficulty`) in `data/unified/` (with HF Dataset primary loading + local Parquet fallback).
- **Task Prefixes:** Preserve exact directional prefixes used during export (`translate English to Lojban: `, `Lojban word for: `, `translate Lojban to English: `, and `define Lojban word: `).
- **Target Model:** `google/flan-t5-small` (Hugging Face), preserving Ticket 0004's `active_vocab.json` SentencePiece vocabulary extension and two-stage training design.
- **Validator:** `camxes.js` (deterministic PEG parser) for evaluating generated Lojban outputs.

## Requirements

### 1. Training Configuration (`train_flan_t5_lojban.py`)
- Load the bidirectional Parquet dataset splits with zero leakage across `train`, `validation`, and `test`.
- Preserve Ticket 0004's pruned native SentencePiece extension (`active_vocab.json`, `34,289` vocab size), two-stage training (Stage 1 frozen-backbone embedding + `lm_head` warmup, Stage 2 full fine-tuning), `warmup_steps`, and `fp16=False` (`bf16=True` when CUDA bf16 is supported, `fp32` otherwise).
- Compute and log actual 99th-percentile token lengths (`input_text` and `target_text`) before truncation at `max_length=256`.
- Configure `Seq2SeqTrainer` with:
  - Gradient accumulation (`gradient_accumulation_steps`) to hit an effective batch size of `32`–`64`.
  - Evaluation & checkpointing per epoch (`save_total_limit`, `load_best_model_at_end=True`, `metric_for_best_model="chrf++"` or `"eval_loss"`), plus `EarlyStoppingCallback(early_stopping_patience=3)`.
  - Deterministic seeding (`seed=42`).
- Export best model weights, tokenizer config, and `training_args.json` (plus run metadata) to `artifacts/flan-t5-small-lojban-v2/`.

### 2. Evaluation & Deterministic Validation (`eval_flan_t5_lojban.py`)
Run evaluation on the held-out `test` split across both directions and all tiers (`tier_0_lexical`, `tier_1_simple`, `tier_2_compound`, `tier_3_reasoning`):
- **Standard Metrics:** Compute `sacreBLEU` and `chrF++` separately for `en2jbo` and `jbo2en`, plus breakdown by `tier` (and lexical vs. full-sentence task prefixes).
- **Grammaticality & Lexical Rate (`en2jbo`):**
  - Full sentences (`translate English to Lojban: `): Pipe generated Lojban predictions through `camxes.js` (greedy 1-beam and optional 5-beam reranked) and log the exact **% valid Lojban parse rate** as primary grammaticality KPI.
  - Lexical items (`Lojban word for: `): Evaluate separately via `camxes.js`/morphology check and exact/normalized match against target so single-word lexical rows do not skew full-sentence syntax metrics.
- **Error Dump:** Export all `camxes.js`-rejected full-sentence predictions (along with source prompt, target, and tier) to `eval_ungrammatical.jsonl`.
- **Inference Smoke Test:** Run 10 unseen/test English and Lojban prompts (both directions) using `artifacts/flan-t5-small-lojban-v2/`.

### 3. Packaging, Notebook Sync & Reproducibility
- Update `Train_Flan_T5_Lojban.ipynb` to act as a thin, clean Colab/Kaggle runner calling `train_flan_t5_lojban.py` and `eval_flan_t5_lojban.py`.
- Add `artifacts/` and `eval_ungrammatical.jsonl` to `.gitignore`.
- Write `EVAL_REPORT.md` summarizing hyperparameters, train/val/test row counts, `p99` token lengths, `en2jbo` vs. `jbo2en` and per-tier `chrF++` / `sacreBLEU`, `camxes.js` full-sentence pass rate, lexical pass rate, and 10-prompt inference smoke outputs (generated from local smoke run and ready to be overwritten after full GPU training).

## Acceptance Criteria
- [ ] Local CPU smoke training (`64–128` rows, `1–2` steps) and unit tests complete cleanly with zero NaN loss/gradients and export `artifacts/flan-t5-small-lojban-v2/`.
- [ ] `EVAL_REPORT.md` is generated with separate `sacreBLEU` and `chrF++` metrics for both translation directions and all 4 tiers (`tier_0_lexical`..`tier_3_reasoning`).
- [ ] `en2jbo` full-sentence test predictions are validated via `camxes.js`, with pass rate reported separately from lexical items and failures saved to `eval_ungrammatical.jsonl`.
- [ ] Inference smoke test runs cleanly on 10 English and Lojban test prompts using `artifacts/flan-t5-small-lojban-v2/`.

---
### Clarification Log
- **Agent:**
  1. Execution scope & hardware: Local machine has CPU-only PyTorch (`2.15.0+cpu`). Implement scripts and verify with a fast local CPU smoke run + unit tests while leaving full multi-epoch training on the 100,938-row `train.parquet` for Kaggle/Colab GPU?
  2. Relationship to Ticket 0004 (`Train_Flan_T5_Lojban.ipynb`): Preserve Ticket 0004's `active_vocab.json` SentencePiece extension, two-stage training, `warmup_steps`, and `fp16=False`, while adding `early_stopping_patience=3`, gradient accumulation, 99th-percentile token logging, and `artifacts/flan-t5-small-lojban-v2/` export? Update `Train_Flan_T5_Lojban.ipynb` to call the scripts?
  3. Dataset schema & lexical rows: Use actual columns (`direction` `en2jbo`/`jbo2en`, `tier` `tier_0_lexical`..`tier_3_reasoning`) and separate `camxes.js` pass rates for full sentences (`translate English to Lojban: `) vs. lexical items (`Lojban word for: `)?
  4. Artifacts & git tracking: `.gitignore` `artifacts/` and `eval_ungrammatical.jsonl`, commit scripts, notebook, tests, and `EVAL_REPORT.md`, and follow the `tickets` workflow?
- **User:**
  1. Local CPU = Implementation + Smoke Test Only (`64–128` rows, `1–2` steps) + unit tests; leave full multi-epoch training on `100,938` rows for Kaggle/Colab GPU via `Train_Flan_T5_Lojban.ipynb`.
  2. Preserve Ticket 0004's design (`active_vocab.json` 34,289-token SentencePiece extension, two-stage training, `warmup_steps`, `fp16=False` / `bf16` when supported else `fp32`), layer on `early_stopping_patience=3`, gradient accumulation (effective batch size 32–64), 99th-percentile token-length logging, and `artifacts/flan-t5-small-lojban-v2/`; sync `Train_Flan_T5_Lojban.ipynb` as a thin runner calling `train_flan_t5_lojban.py` and `eval_flan_t5_lojban.py`.
  3. Use actual Parquet schema (`direction`, `tier` `tier_0_lexical`..`tier_3_reasoning`) and all 4 prompt prefixes; report `camxes.js` grammaticality separately for full sentences (`translate English to Lojban: `) as primary KPI and lexical items (`Lojban word for: `) separately.
  4. `.gitignore` `artifacts/` and `eval_ungrammatical.jsonl`; commit `train_flan_t5_lojban.py`, `eval_flan_t5_lojban.py`, `Train_Flan_T5_Lojban.ipynb`, unit/smoke tests, and `EVAL_REPORT.md`; follow standard `tickets` workflow on branch `0005-bidirectional-flan-t5-v2-pipeline`.

---
### Completion Summary
- **Ticket:** 0005-bidirectional-flan-t5-v2-pipeline
- **Branch:** `0005-bidirectional-flan-t5-v2-pipeline`
- **Summary of Changes:**
  - Created [train_flan_t5_lojban.py](file:///C:/Users/samue/Projects/lojban-dataset/train_flan_t5_lojban.py) preserving Ticket 0004's `active_vocab.json` (`34,289` tokens) SentencePiece extension, two-stage training (Stage 1 frozen-backbone embedding/`lm_head` warmup + Stage 2 full fine-tuning), `warmup_steps`, and `fp16=False`, while adding deterministic seeding (`seed=42`), split leakage verification (`verify_zero_leakage`), pre-truncation `p95`/`p99`/`max` token-length logging, `gradient_accumulation_steps` (effective batch size `32` in full runs), `EarlyStoppingCallback(early_stopping_patience=3)`, finite-loss checks, and standardized export to `artifacts/flan-t5-small-lojban-v2/`.
  - Created [eval_flan_t5_lojban.py](file:///C:/Users/samue/Projects/lojban-dataset/eval_flan_t5_lojban.py) evaluating `chrF++` and `sacreBLEU` per `direction` (`en2jbo`, `jbo2en`) and per `tier` (`tier_0_lexical`..`tier_3_reasoning`), separating full-sentence `camxes.js` grammaticality KPIs (`translate English to Lojban: `) from lexical items (`Lojban word for: `), dumping `camxes.js` failures to `eval_ungrammatical.jsonl`, running a 10-prompt inference smoke test, and generating [EVAL_REPORT.md](file:///C:/Users/samue/Projects/lojban-dataset/EVAL_REPORT.md).
  - Synced [Train_Flan_T5_Lojban.ipynb](file:///C:/Users/samue/Projects/lojban-dataset/Train_Flan_T5_Lojban.ipynb) as a thin Colab/Kaggle/Local runner delegating to `train_flan_t5_lojban.py` and `eval_flan_t5_lojban.py`.
  - Updated [.gitignore](file:///C:/Users/samue/Projects/lojban-dataset/.gitignore) to exclude `artifacts/` and `eval_ungrammatical.jsonl`, and expanded [tests/test_train_notebook.py](file:///C:/Users/samue/Projects/lojban-dataset/tests/test_train_notebook.py) with tests for leakage checks, token length stats, `fp16=False`/gradient accumulation args, separated sentence vs. lexical evaluation, and report generation.
- **Files Modified / Added:**
  - [train_flan_t5_lojban.py](file:///C:/Users/samue/Projects/lojban-dataset/train_flan_t5_lojban.py)
  - [eval_flan_t5_lojban.py](file:///C:/Users/samue/Projects/lojban-dataset/eval_flan_t5_lojban.py)
  - [Train_Flan_T5_Lojban.ipynb](file:///C:/Users/samue/Projects/lojban-dataset/Train_Flan_T5_Lojban.ipynb)
  - [EVAL_REPORT.md](file:///C:/Users/samue/Projects/lojban-dataset/EVAL_REPORT.md)
  - [.gitignore](file:///C:/Users/samue/Projects/lojban-dataset/.gitignore)
  - [tests/test_train_notebook.py](file:///C:/Users/samue/Projects/lojban-dataset/tests/test_train_notebook.py)
  - [tickets/0005-bidirectional-flan-t5-v2-pipeline.complete.md](file:///C:/Users/samue/Projects/lojban-dataset/tickets/0005-bidirectional-flan-t5-v2-pipeline.complete.md)
- **Verification Results:**
  - `.\.venv\Scripts\python.exe -m pytest -v tests/test_notebook_pipeline.py tests/test_train_notebook.py` → `14 passed, 3 warnings in 12.45s`
  - Local CPU smoke train (`train_flan_t5_lojban.py --smoke-test --data-source local_parquet --smoke-train-rows 64 --smoke-eval-rows 32`) → exited `0`; `34,289` vocab, finite Stage 1 (`545.3`) and Stage 2 (`531.0`) losses, exported `artifacts/flan-t5-small-lojban-v2/`.
  - Local CPU smoke eval (`eval_flan_t5_lojban.py --smoke-test --data-source local_parquet --smoke-eval-rows 32 --rerank-sample 4`) → exited `0`; generated [EVAL_REPORT.md](file:///C:/Users/samue/Projects/lojban-dataset/EVAL_REPORT.md) and `eval_ungrammatical.jsonl`.
