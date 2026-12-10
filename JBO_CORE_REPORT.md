# `JboNativeLogicCore` Pipeline Report

> **Run Mode:** Local CPU Smoke Verification (`128` train / `32` val rows, `2` epochs)
> **Architecture:** 5-Stage `Encoder -> Pre-CNN -> Bidirectional Attention -> Post-CNN -> Prefix-Causal Decoder` (`flax.nnx` + Optax)

## 1. Lojban-Only Tokenizer (`artifacts/jbo_tokenizer/jbo_2048.model`)

- **Corpus Extracted (`data/unified/*.parquet`):** `53,399` unique Lojban sentences (`en2jbo` targets + prefix-stripped `jbo2en` inputs)
- **Gismu Wordlist (`data/cache/gismu.txt`):** Locked `1,662` atomic primitives (`CORE_CMAVO` + `gismu` as `\u2581`-prefixed `user_defined_symbols`)
- **Vocabulary Size:** `2,048` (`4` special IDs `<pad>=0`, `<unk>=1`, `<s>=2`, `</s>=3`, `1,662` atomic primitives, `382` subword/character slots)
- **Normalization:** `identity` (preserves Lojban `.i` pause dots and `'` apostrophes)
- **Sample Verification:** `"ganai lo spati cu pelxu .i lo djacu cu se pilno ki'u lo nu kurji"` → `15` tokens (`0` `<unk>`, exact `1:1` token-to-word mapping)

## 2. Deterministic Logic & Farm-Bot Dataset (`data/lojban_logic/`)

- **Generator:** [generate_logic_dataset.py](file:///C:/Users/samue/Projects/lojban-dataset/src/jbo_core/generate_logic_dataset.py)
- **Validation:** `5,200 / 5,200` unique `(premise, conclusion)` pairs passed `camxes.js` (**`100.0%` pass rate**; `0` rejected)
- **Zero-Overlap Splits:** `train = 4,164`, `val = 518`, `test = 518`
- **Domain Mix:**
  - `formal_logic`: `1,600` pairs (`modus_ponens`, `modus_tollens`, `chained_implication`, `conjunction_elim`, `disjunctive_syllogism`, `universal_instantiation`, `transitive_spatial`, `transitive_causal`, `place_conversion_se`, `place_conversion_te`)
  - `farm_bot`: `3,600` pairs across `12` enclosure zones (`irrigation_dry`, `irrigation_dry_rule`, `irrigation_overwatered`, `leaf_chlorosis`, `soil_ph_high_acid`, `frost_protection`, `heat_mitigation`, `pest_removal`, `harvest_ripe`, `healthy_monitor`, `battery_recharge`, `tank_refill`)

## 3. Core Model & Coral Edge TPU Budget (`src/jbo_core/jbo_core.py`)

| Parameter / Hyperparameter | Value |
|---|---|
| `vocab_size` | `2048` |
| `d_model` / `n_heads` / `d_ff` | `256` / `4` (`d_head=64`) / `512` |
| `conv_kernel` | `5` (depthwise-separable Conv1D, `ReLU6`) |
| `enc_len` / `dec_len` | `96` / `32` (total prefix+causal `128`) |
| Total Trainable Parameters | `3,329,024` (`~3.33 MB` in INT8, well under Coral `6.5–7.5 MB` SRAM) |
| Output Logits Shape | `(B, 32, 2048)` |

## 4. Local CPU Smoke Training & `camxes.js` Evaluation (`artifacts/jbo_core_v1/`)

- **Command:** `.\.venv\Scripts\python.exe src\jbo_core\train_and_export_jbo_core.py --smoke-test`
- **Optimizer:** Optax `AdamW` (`peak_lr=0.0006`, cosine decay, `clip_by_global_norm(1.0)`, `weight_decay=0.01`)
- **Smoke Subset:** `train=128`, `val=32`, `batch_size=16`, `epochs=2`

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|---:|---:|---:|---:|---:|
| 1 | `5.7484` | `0.1537` | `4.3035` | `0.3116` |
| 2 | `3.9612` | `0.3531` | `3.9009` | `0.3877` |

- **`camxes.js` Greedy Decode Check (`n=32`):** `0 / 32` (`0.0%`) after 2 smoke epochs (expected for `16` gradient steps; full multi-epoch training over `4,164` pairs runs on GPU/TPU).
- **Checkpoint Saved:** `artifacts/jbo_core_v1/model_params.npz`, `config.json`, `train_eval_summary.json`.
- **Coral TFLite INT8 Export:** `export_coral_int8_tflite` is implemented in [train_and_export_jbo_core.py](file:///C:/Users/samue/Projects/lojban-dataset/src/jbo_core/train_and_export_jbo_core.py) for `--export-tflite` on Linux/Colab with TensorFlow (`jax2tf` + `TFLiteConverter`); local Windows Python `3.15` environment lacks `tensorflow` wheels and cleanly raises an informative `RuntimeError`.
