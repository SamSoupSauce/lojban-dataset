# Flan-T5-small Lojban v2 Evaluation Report

> **Run Mode:** SMOKE TEST (Local CPU Verification — replace after full Kaggle/Colab GPU run)
> **Artifact Directory:** `C:\Users\samue\Projects\lojban-dataset\artifacts\flan-t5-small-lojban-v2`

## 1. Training Configuration & Dataset Summary

| Parameter | Value |
|---|---|
| Base Model | `google/flan-t5-small` |
| Extended Vocab Size | `34289` |
| Seed | `42` |
| Precision | `fp32` (`fp16=False`) |
| Max Sequence Length | `256` |
| Batch Size × Grad Accum | `4` × `1` = `4` |
| Stage 1 (Emb/Head Warmup) | `lr=0.0005`, `epochs=1`, `warmup_steps=0`, `loss=545.315` |
| Stage 2 (Full Fine-Tune) | `lr=0.0002`, `epochs=1`, `warmup_steps=0`, `patience=3`, `loss=531.0313` |
| Split Row Counts | `train=64`, `validation=32`, `test=32` |

### Token Length Percentiles (Pre-Truncation)

| Split | Measured | Source p95 / p99 / max | Target p95 / p99 / max | Over Cap |
|---|---:|---|---|---:|
| `train` | 64 | 37 / 65 / 84 | 35 / 53 / 74 | src=0, tgt=0 |
| `validation` | 32 | 48 / 56 / 57 | 41 / 49 / 50 | src=0, tgt=0 |
| `test` | 32 | 34 / 37 / 38 | 27 / 30 / 31 | src=0, tgt=0 |

## 2. Evaluation by Translation Direction (`test` split)

| Direction | Rows | chrF++ | sacreBLEU |
|---|---:|---:|---:|
| `en2jbo` | 16 | 1.31 | 0.00 |
| `jbo2en` | 16 | 1.43 | 0.00 |

## 3. Evaluation by Curriculum Tier

| Tier | Rows | chrF++ | sacreBLEU |
|---|---:|---:|---:|
| `tier_0_lexical` | 8 | 0.63 | 0.00 |
| `tier_1_simple` | 8 | 1.98 | 0.00 |
| `tier_2_compound` | 8 | 1.37 | 0.00 |
| `tier_3_reasoning` | 8 | 1.43 | 0.00 |

## 4. `camxes.js` Grammaticality & Lexical Evaluation (`en2jbo`)

### Full Sentences (`translate English to Lojban: ` — Primary Grammaticality KPI)

- **Greedy (1-beam) Pass Rate:** `0/16` (**0.00%**)
- **Reranked (5-beam) Pass Rate:** `1/4` (**25.00%**)
- **Rejected Predictions Dumped:** `16` rows written to `C:\Users\samue\Projects\lojban-dataset\eval_ungrammatical.jsonl`

### Lexical Items (`Lojban word for: ` — Evaluated Separately)

- `test` split contains `0` `Lojban word for:` rows (bare single-word lexical rows live in `train` under `Lojban word for:` / `define Lojban word:`, while `test` `tier_0_lexical` contains short phrase/sentence rows).

## 5. 10-Prompt Inference Smoke Test

| # | Direction | Input | Output | `camxes.js` |
|---:|---|---|---|---|
| 1 | `en2jbo` | The small computer thinks in Lojban. | reheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheat | INVALID |
| 2 | `en2jbo` | I am learning Lojban because I have a good idea. | reheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheat | INVALID |
| 3 | `en2jbo` | Three plus five equals eight, so we need two more. | debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit | VALID (beam #3) |
| 4 | `en2jbo` | The hungry dog ran quickly toward the house. | reheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheat | INVALID |
| 5 | `en2jbo` | Please tell me where the library is located. | debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit debit | VALID (beam #3) |
| 6 | `jbo2en` | .i mi tadni la .lojban. ki'u lo nu mi pu finti lo xamgu sampla | reheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheatreheat | N/A (jbo2en) |
| 7 | `jbo2en` | lo gerku cu sutra bajra fa'a lo zdani | blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack | N/A (jbo2en) |
| 8 | `jbo2en` | xu do djuno lo du'u ma kau klama | blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack | N/A (jbo2en) |
| 9 | `jbo2en` | mi nelci lo nu citka lo plise | blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack | N/A (jbo2en) |
| 10 | `jbo2en` | pa su'i re du ci | blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack blackjack | N/A (jbo2en) |
