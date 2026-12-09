# Stage 3 Lojban Dataset Audit Report

- **Run Mode:** `FULL_SCALE`
- **Final Clean Validated Rows:** `4,000` (`camxes.js` pass rate: `4000/4000` = **100.0%**)
- **Train / Eval Split:** `3,607` train / `393` held-out eval (zero overlap verified)
- **Generation Batch Stats (this run):** attempted `0`, accepted `0`, rejected `0` (pass rate: **0.0%**)

## 1. Macro-Bucket Distribution vs. Target Quotas
| Macro Bucket | Count | Actual Share | Target Share |
| --- | ---: | ---: | ---: |
| `logic` | 1,400 | 35.0% | 35.0% |
| `math` | 1,400 | 35.0% | 35.0% |
| `coding` | 1,200 | 30.0% | 30.0% |

## 1b. Difficulty Distribution
| Difficulty | Count | Share |
| --- | ---: | ---: |
| `easy` | 1,334 | 33.4% |
| `medium` | 1,334 | 33.4% |
| `hard` | 1,332 | 33.3% |

## 2. Fine-Grained Category Breakdown
| Category | Bucket | Count |
| --- | --- | ---: |
| `causal_counterfactual` | `logic` | 127 |
| `causal_physics_and_entailment` | `logic` | 127 |
| `code_concurrency_race_conditions` | `coding` | 400 |
| `code_debugging` | `coding` | 400 |
| `code_loop_invariants_bounds` | `coding` | 400 |
| `constraint_satisfaction_backtracking` | `logic` | 127 |
| `constraint_verification` | `logic` | 127 |
| `epistemic_bayesian_evidence` | `logic` | 127 |
| `epistemic_uncertainty` | `logic` | 127 |
| `formal_logic` | `logic` | 128 |
| `formal_logic_boolean_de_morgan` | `logic` | 128 |
| `formal_logic_nested_quantifiers` | `logic` | 128 |
| `math_algebra_systems` | `math` | 467 |
| `math_arithmetic` | `math` | 467 |
| `math_number_theory_modular` | `math` | 466 |
| `planning_decomposition` | `logic` | 127 |
| `planning_dependency_critical_path` | `logic` | 127 |

## 3. Rejection & Dedupe Audit
- **Total rejected log entries (`rejected_stage3.jsonl`):** 0
- **Total deduped log entries (`deduped_removed.jsonl`):** 0

## 4. Lexical Diversity & Capacity Stats
- **Unique `gismu`:** 122 (total occurrences: 22,833)
- **Unique `lujvo`:** 28 (total occurrences: 3,757)
- **Unique `cmavo`:** 105 (total occurrences: 79,778)
- **Estimated Flan-T5 Tokens (EN):** min=8, avg=24.8, p95=45, max=54
- **Estimated Flan-T5 Tokens (JBO):** min=10, avg=40.4, p95=67, max=84

### Top 20 `gismu`
`fendi` (1127), `cipra` (963), `porsi` (716), `zmadu` (539), `bandu` (510), `nibli` (507), `pilno` (498), `klani` (485), `gunka` (473), `ckiku` (471), `cmima` (435), `judri` (431), `galfi` (421), `denpa` (413), `fliba` (380), `tcana` (367), `stika` (360), `sorcu` (351), `pagbu` (351), `benji` (339)

### Top 15 `lujvo`
`sampla` (979), `samru'e` (799), `toljetnu` (313), `dubjavme'a` (199), `datnyvau` (169), `jimtybancu` (137), `tolcitno` (118), `javnynatfe` (102), `samcfila` (98), `datnyplatu` (85), `kricycenba` (85), `tolcpacu` (76), `kanjyjalge` (65), `selsisku` (57), `samciste` (53)

### Top 15 3-Word Openings
- `ki'u lo nu`: 140
- `va'o lo da'i`: 140
- `pa mai ko`: 136
- `ganai ge li`: 115
- `va'o lo nu`: 94
- `ko sruma lo`: 90
- `lo nu fendi`: 75
- `te zu'e lo`: 68
- `ro da poi`: 53
- `pa mai le`: 45
- `lo nu li`: 43
- `lo drani kricycenba`: 43
- `lo nu benji`: 43
- `lo nu cipra`: 42
- `lo nu platyfendi`: 42
