# Ticket: Extend Stage 3 Lojban (`camxes`) Notebook with Validation, Dedupe, and Active Audit

## Objective
Extend the existing Colab-downloaded Jupyter notebook designed to generate the **Stage 3 (`camxes`-validated) Lojban dataset** to scale from ~1,800 manual rows to **4,000 total validated rows** (~2,200 new synthetic rows) for **Flan-T5-small v2 (80M)** curriculum fine-tuning. Do **not** rewrite from scratch—build directly onto the existing notebook and preserve its schema and working setup.

## Step 0: Pre-Flight Safety & Local Environment Checks
Before modifying any notebook cells or running generation:
1. **Backup the Original Notebook:** Save an untouched copy of the downloaded `.ipynb` (e.g., `*_backup.ipynb`) before editing cells in place.
2. **Verify `node` on PATH:** Confirm `node --version` succeeds locally and that `camxes.js` executes cleanly from Python/subprocess before debugging or editing parser logic.
3. **Portability / Strip Colab-isms:** Guard or replace any Colab-specific calls (`google.colab.drive`, `userdata.get()`, `!apt-get`, hardcoded `/content/drive/...` paths) using an `IN_COLAB` detection check so the notebook runs locally using `.env` / `os.environ` API keys and local paths while staying portable if pushed back to Colab.

## Step 1: Inspect Existing Notebook & Data
1. Locate the existing Stage 3 `camxes` generation notebook and the current dataset files (base corpus + ~1,800 manual Stage 3 rows).
2. Extract the exact record schema (field names, prompt/target format, metadata fields) so all new cells and generated rows match it strictly.
3. Profile the existing ~1,800 Stage 3 rows (category counts, top `gismu`/`cmavo`, common opening patterns) to guide variety targets.

## Step 2: Add an Idempotent Dedupe Cell (Runnable Before & After)
Add a dedicated, standalone **Dedupe Cell** that can be run safely both **before** generation (to clean the existing ~1,800 rows and build a fast lookup index) and **after** generation (to verify the merged dataset):
- **Exact Deduplication:** Normalize whitespace/casing and remove exact duplicate prompts or Lojban targets.
- **Near-Deduplication:** Flag and remove near-duplicates using n-gram / Jaccard similarity above a configurable threshold.
- **State Export:** Persist/expose the active seen-set (e.g., normalized hashes) so the generation cell can reject duplicates on the fly.
- **Audit Trail:** Write removed duplicates to `deduped_removed.jsonl` with the reason (`exact` vs. `near_dup`) and print a concise before/after row count summary.

## Step 3: Extend Generation Cells with Deterministic Validation Gates
Modify the notebook's generation loop so every newly generated row must pass all deterministic checks before being accepted:
1. **Schema Gate:** Valid JSON/record structure matching the existing dataset; no missing, null, or empty required fields.
2. **Formal Syntax Gate (`camxes.js`):** Every Lojban string in the row must parse cleanly through `camxes.js` with zero syntax errors.
3. **Live Dedupe Gate:** Check each candidate against the seen-set from the Dedupe Cell before accepting.
4. **Incremental Checkpointing:** Generate in batches of 25–50 rows. Append passing rows immediately to the output file and log all failed rows with exact failure reasons to `rejected_stage3.jsonl` so runs are resumable.

## Step 4: Add Active Variety Audit (In-Loop & Summary Cell)
- **Category Quotas:** Steer generation to balance the full 4,000-row Stage 3 set across roughly:
  - ~35% Multi-clause logic & conditionals (`ganai ... gi`, `ki'u`, `ri'a`, nested `lo nu` / `lo du'u`, negation/quantifiers)
  - ~35% Math & quantitative reasoning
  - ~30% Coding & algorithmic reasoning
- **Rolling Diversity Check:** Every **250 accepted rows**, compute `gismu` and opening-template frequencies. If any non-structural `gismu` or template exceeds ~8–10% of the recent batch, automatically inject a negative-constraint list into the next batch prompt and print 5 random passing rows for quick spot-checking.
- **Capacity Calibration:** Keep sequences within Flan-T5-small's realistic token/80M capacity window.

## Step 5: Mandatory Dry Run Before Full Scale
Before running the full 4,000-row generation:
1. Execute a capped test run of **25–50 rows** end-to-end.
2. Verify that the pre-run Dedupe Cell, `camxes.js` syntax gate, live dedupe rejection, `rejected_stage3.jsonl` logging, and incremental JSONL checkpointing all work cleanly with zero errors.
3. Only proceed to the full target count once the dry run passes cleanly.

## Step 6: Final Notebook Flow & Deliverables
Organize the extended notebook into a clean, top-to-bottom execution flow:
1. `Config, Portability Check & Load`
2. `Dedupe Cell (Pre-Run)`
3. `Validated Generation Loop (with camxes.js, Dry-Run Toggle & Active Audit)`
4. `Dedupe Cell (Post-Run)`
5. `Final Audit Report & Stratified Eval Split`

**Outputs:**
- Untouched backup of original notebook (`*_backup.ipynb`).
- Updated, locally runnable Stage 3 generation notebook.
- Clean, validated, deduplicated dataset (`~4,000` Stage 3 rows).
- `rejected_stage3.jsonl` and `deduped_removed.jsonl`.
- `audit_report.md` (pass rates, category breakdown, lexical diversity, top `gismu`).
- Held-out stratified **eval split** (~350–400 Stage 3 rows, zero overlap with training).

---
### Clarification Log
- **Agent:**
  1. Where is the existing ~1,800-row Stage 3 file located, and what format/fields does it have beyond `en`, `jbo`, `tier`, and `category`?
  2. Which LLM provider/SDK and model should the new generation loop use?
  3. Is there a specific virtualenv/conda environment or Node.js path to use, or should I check/install dependencies locally and clone `lojban/ilmentufa`?
  4. Should I run the full ~2,200-row generation or stop after the 25–50 row dry run for sign-off?
  5. What defaults do you want for near-dedupe similarity, Flan-T5-small length caps, and category label names?
  6. What should be `.gitignore`d vs. committed to GitHub?
- **User:**
  1. Existing ~1,800 Stage 3 Rows: The file is `english-lojban-corupus-3.jsonl` (placed in the repo root). Inspect it directly to confirm fields and match its exact schema.
  2. Generation Provider: Don't wire up an external API key for this run—generate the synthetic batches directly yourself and pipe them through the notebook's deterministic validation, `camxes.js` syntax gate, and dedupe cells (keep the generation cell clean/modular so an API client can be plugged in later).
  3. Local Environment: Create a local `.venv` in the workspace, install `datasets` and any missing Python dependencies, and clone `lojban/ilmentufa` locally. Check if `node` is installed anywhere off-PATH; if missing, install it or pause and let the user know before running the parser gate.
  4. Execution Scope: Stop after the 25–50 row dry run so the user can inspect outputs, pass rates, and dedupe logs first. Scale to 4,000 rows after sign-off.
  5. Dedupe & Capacity Thresholds: Use Jaccard `0.85` on word 3-grams for near-dedupe, cap `en`/`jbo` length at ~128–256 T5 tokens for Flan-T5-small, and match exact `category` label names in `english-lojban-corupus-3.jsonl` (falling back to `logic`, `math`, `coding` if needed).
  6. Git Tracking: Add `.env`, `.venv/`, `ilmentufa/`, `rag_pack/`, and intermediate/rejected `*.jsonl` logs to `.gitignore`. Commit `Notebook.ipynb`, `Notebook_backup.ipynb`, `audit_report.md`, and the final clean dataset + held-out eval split.

---
### Completion Summary
- **Ticket:** 0001-extend-stage3-camxes-notebook
- **Branch:** `0001-extend-stage3-camxes-notebook`
- **Summary of Changes:**
  - Saved untouched original notebook as `Notebook_backup.ipynb` and added `.gitignore` for `.env`, `.venv/`, `ilmentufa/`, `rag_pack/`, and intermediate/rejected JSONL logs.
  - Set up local `.venv` (`datasets`, `nbformat`, `nbclient`, `ipykernel`, `pytest`, `python-dotenv`), cloned `lojban/ilmentufa`, and added portable `IN_COLAB` / `.env` / `NODE_BIN` / `ilmentufa` path resolution.
  - Extended `Notebook.ipynb` into the 5-stage top-to-bottom workflow (preserving original Stage 1/2 RAG-pack cells under `CONFIG["run_corpus_rag_pack"] = False`) and fixed `camxes_analyze_batch` to use `stdin` transport and `camxes_postproc.js` `'CJ'` mode for accurate `gismu`/`lujvo`/`cmavo` extraction.
  - Added idempotent Pre-Run and Post-Run Dedupe cells (normalized exact matching + inverted word 3-gram index with Jaccard `>= 0.85`), baseline `camxes.js` validation, Schema + Flan-T5-small (`<= 256` tokens) gate, live `camxes.js` syntax gate, incremental JSONL checkpointing (`rejected_stage3.jsonl`, `deduped_removed.jsonl`), active category-quota steering (35% logic / 35% math / 30% coding), and rolling 250-row diversity audit.
  - Completed the 25–50 row dry run (`42/50` accepted, `1,252` total clean), received user sign-off, and scaled agent-driven synthetic batches to **4,000 clean `camxes.js`-validated rows** (`1,397` logic `34.9%`, `1,419` math `35.5%`, `1,184` coding `29.6%`) with a stratified **3,600 train / 400 eval** split (zero overlap verified) and `audit_report.md`.
- **Files Modified / Added:**
  - [Notebook.ipynb](file:///C:/Users/samue/Projects/lojban-dataset/Notebook.ipynb)
  - [Notebook_backup.ipynb](file:///C:/Users/samue/Projects/lojban-dataset/Notebook_backup.ipynb)
  - [.gitignore](file:///C:/Users/samue/Projects/lojban-dataset/.gitignore)
  - [audit_report.md](file:///C:/Users/samue/Projects/lojban-dataset/audit_report.md)
  - [stage3_clean.jsonl](file:///C:/Users/samue/Projects/lojban-dataset/stage3_clean.jsonl)
  - [stage3_train.jsonl](file:///C:/Users/samue/Projects/lojban-dataset/stage3_train.jsonl)
  - [stage3_eval.jsonl](file:///C:/Users/samue/Projects/lojban-dataset/stage3_eval.jsonl)
  - [tests/test_notebook_pipeline.py](file:///C:/Users/samue/Projects/lojban-dataset/tests/test_notebook_pipeline.py)
  - [tickets/0001-extend-stage3-camxes-notebook.complete.md](file:///C:/Users/samue/Projects/lojban-dataset/tickets/0001-extend-stage3-camxes-notebook.complete.md)
- **Verification Results:**
  - `.\.venv\Scripts\python.exe -m pytest -v tests/test_notebook_pipeline.py` -> `6 passed in 0.91s`
  - Full-scale `Notebook.ipynb` execution (`nbclient`) -> `4,000/4,000` (`100.0%`) `camxes.js` pass rate, `0` post-run duplicates removed, `3,600` train / `400` eval with zero overlap on `id`, normalized `en`, and normalized `jbo`.
