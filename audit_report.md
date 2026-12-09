# Stage 3 Lojban Dataset Audit Report

- **Run Mode:** `FULL_SCALE`
- **Final Clean Validated Rows:** `4,000` (`camxes.js` pass rate: `4000/4000` = **100.0%**)
- **Train / Eval Split:** `3,600` train / `400` held-out eval (zero overlap verified)
- **Generation Batch Stats (this run):** attempted `516`, accepted `423`, rejected `93` (pass rate: **82.0%**)

## 1. Macro-Bucket Distribution vs. Target Quotas
| Macro Bucket | Count | Actual Share | Target Share |
| --- | ---: | ---: | ---: |
| `logic` | 1,397 | 34.9% | 35.0% |
| `math` | 1,419 | 35.5% | 35.0% |
| `coding` | 1,184 | 29.6% | 30.0% |

## 2. Fine-Grained Category Breakdown
| Category | Bucket | Count |
| --- | --- | ---: |
| `causal_counterfactual` | `logic` | 164 |
| `causal_physics_and_entailment` | `logic` | 121 |
| `code_concurrency_race_conditions` | `coding` | 309 |
| `code_debugging` | `coding` | 448 |
| `code_loop_invariants_bounds` | `coding` | 427 |
| `constraint_satisfaction_backtracking` | `logic` | 82 |
| `constraint_verification` | `logic` | 134 |
| `epistemic_bayesian_evidence` | `logic` | 100 |
| `epistemic_uncertainty` | `logic` | 135 |
| `formal_logic` | `logic` | 192 |
| `formal_logic_boolean_de_morgan` | `logic` | 111 |
| `formal_logic_nested_quantifiers` | `logic` | 110 |
| `math_algebra_systems` | `math` | 500 |
| `math_arithmetic` | `math` | 477 |
| `math_number_theory_modular` | `math` | 442 |
| `planning_decomposition` | `logic` | 139 |
| `planning_dependency_critical_path` | `logic` | 109 |

## 3. Rejection & Dedupe Audit
- **Total rejected log entries (`rejected_stage3.jsonl`):** 1,325
  - `generation` / `camxes_syntax_error`: 901
  - `generation` / `exact_dup`: 40
  - `generation` / `near_dup`: 73
  - `pre_run` / `baseline_camxes_syntax_error`: 311
- **Total deduped log entries (`deduped_removed.jsonl`):** 119
  - `pre_run` / `exact`: 119

## 4. Lexical Diversity & Capacity Stats
- **Unique `gismu`:** 386 (total occurrences: 25,915)
- **Unique `lujvo`:** 151 (total occurrences: 4,383)
- **Unique `cmavo`:** 146 (total occurrences: 88,157)
- **Estimated Flan-T5 Tokens (EN):** min=16, avg=31.1, p95=46, max=242
- **Estimated Flan-T5 Tokens (JBO):** min=18, avg=45.2, p95=72, max=98

### Top 20 `gismu`
`cipra` (1014), `porsi` (731), `dilcu` (638), `ckiku` (611), `galfi` (590), `nibli` (553), `cmima` (540), `rinka` (533), `datni` (480), `zmadu` (479), `pilno` (472), `bandu` (472), `gunka` (459), `fendi` (435), `ciska` (426), `judri` (418), `klani` (411), `tcidu` (395), `jetnu` (392), `jmina` (388)

### Top 15 `lujvo`
`sampla` (667), `samru'e` (627), `toljetnu` (281), `samcfila` (210), `jimtybancu` (182), `tolcitno` (144), `kanjyjalge` (132), `datnyvau` (128), `javnynatfe` (98), `datnyporsi` (97), `dubjavme'a` (91), `dubjavmau` (82), `selru'a` (80), `selkrici` (76), `logjynibli` (70)

### Top 15 3-Word Openings
- `ca lo nu`: 260
- `lo nu cipra`: 166
- `lo nu li`: 101
- `ki'u lo nu`: 91
- `va'o lo da'i`: 87
- `te zu'e lo`: 77
- `va'o lo nu`: 70
- `lo nu jmina`: 58
- `lo nu basti`: 56
- `pu ro krefu`: 54
- `lo nu zgana`: 51
- `pa mai ko`: 49
- `ko denpa .i`: 48
- `ca ro stapa`: 47
- `pa mai li`: 41
