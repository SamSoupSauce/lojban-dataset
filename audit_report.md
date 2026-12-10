# Stage 3 Lojban Dataset Audit Report

- **Run Mode:** `FULL_SCALE`
- **Final Clean Validated Rows:** `8,011` (`camxes.js` pass rate: `8011/8011` = **100.0%**)
- **Train / Eval Split:** `7,611` train / `400` held-out eval (zero overlap verified)
- **Generation Batch Stats (this run):** attempted `0`, accepted `0`, rejected `0` (pass rate: **0.0%**)

## 1. Macro-Bucket Distribution vs. Target Quotas
| Macro Bucket | Count | Actual Share | Target Share |
| --- | ---: | ---: | ---: |
| `logic` | 2,794 | 34.9% | 35.0% |
| `math` | 2,795 | 34.9% | 35.0% |
| `coding` | 2,422 | 30.2% | 30.0% |

## 1b. Difficulty Distribution
| Difficulty | Count | Share |
| --- | ---: | ---: |
| `easy` | 1,334 | 16.7% |
| `medium` | 1,334 | 16.7% |
| `hard` | 1,332 | 16.6% |

## 2. Fine-Grained Category Breakdown
| Category | Bucket | Count |
| --- | --- | ---: |
| `causal_counterfactual` | `logic` | 290 |
| `causal_physics_and_entailment` | `logic` | 267 |
| `code_concurrency_race_conditions` | `coding` | 743 |
| `code_debugging` | `coding` | 848 |
| `code_loop_invariants_bounds` | `coding` | 831 |
| `constraint_satisfaction_backtracking` | `logic` | 208 |
| `constraint_verification` | `logic` | 261 |
| `epistemic_bayesian_evidence` | `logic` | 225 |
| `epistemic_uncertainty` | `logic` | 283 |
| `formal_logic` | `logic` | 300 |
| `formal_logic_boolean_de_morgan` | `logic` | 217 |
| `formal_logic_nested_quantifiers` | `logic` | 224 |
| `math_algebra_systems` | `math` | 962 |
| `math_arithmetic` | `math` | 930 |
| `math_number_theory_modular` | `math` | 903 |
| `planning_decomposition` | `logic` | 273 |
| `planning_dependency_critical_path` | `logic` | 246 |

## 3. Rejection & Dedupe Audit
- **Total rejected log entries (`rejected_stage3.jsonl`):** 1,228
  - `pre_run` / `baseline_camxes_syntax_error`: 1,228
- **Total deduped log entries (`deduped_removed.jsonl`):** 299
  - `pre_run` / `exact`: 222
  - `pre_run` / `near_dup`: 77

## 4. Lexical Diversity & Capacity Stats
- **Unique `gismu`:** 383 (total occurrences: 49,529)
- **Unique `lujvo`:** 152 (total occurrences: 8,252)
- **Unique `cmavo`:** 145 (total occurrences: 168,362)
- **Estimated Flan-T5 Tokens (EN):** min=8, avg=28.1, p95=46, max=242
- **Estimated Flan-T5 Tokens (JBO):** min=10, avg=43.0, p95=71, max=98

### Top 20 `gismu`
`cipra` (2012), `fendi` (1590), `porsi` (1489), `ckiku` (1130), `galfi` (1047), `nibli` (1036), `pilno` (1019), `zmadu` (1017), `bandu` (1004), `gunka` (976), `klani` (927), `cmima` (925), `judri` (860), `rinka` (855), `denpa` (789), `datni` (717), `dilcu` (700), `ciska` (691), `fliba` (683), `sorcu` (682)

### Top 15 `lujvo`
`sampla` (1683), `samru'e` (1498), `toljetnu` (571), `jimtybancu` (319), `samcfila` (308), `datnyvau` (302), `dubjavme'a` (290), `tolcitno` (267), `javnynatfe` (200), `kanjyjalge` (196), `kricycenba` (150), `tolcpacu` (144), `datnyplatu` (138), `datnyporsi` (138), `selru'a` (122)

### Top 15 3-Word Openings
- `ca lo nu`: 281
- `ki'u lo nu`: 231
- `va'o lo da'i`: 226
- `lo nu cipra`: 207
- `pa mai ko`: 184
- `va'o lo nu`: 175
- `te zu'e lo`: 148
- `ganai ge li`: 146
- `lo nu li`: 144
- `lo nu basti`: 98
- `lo nu fendi`: 96
- `ko sruma lo`: 93
- `lo nu zgana`: 92
- `pu ro krefu`: 86
- `ro da poi`: 82
