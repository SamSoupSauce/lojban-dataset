# Lojban Vocabulary Coverage Gap Report (Train Split)

- **Train Parallel Pairs Audited:** `48,058`
- **Tokenizer Pruning Threshold (`min_freq`):** `>= 10` occurrences in train split
- **Train Sources:** {'english-lojban-corupus-3': 1137, 'english-to-lojban-corpus-4': 3765, 'everyday_conversation': 4978, 'everyday_gapfill': 2705, 'korpora': 23104, 'phrases': 9731, 'stage3_candidates': 2638}
- **Train Tiers:** {'tier_3_reasoning': 7540, 'tier_1_simple': 6583, 'tier_2_compound': 33055, 'tier_0_lexical': 880}

## 1. Official Vocabulary Coverage Summary
| Word Class | Total Official | `>= min_freq` (Keep in T5 Vocab) | `1..min_freq-1` (Under-Covered) | `0` Occurrences (Missing) |
| --- | ---: | ---: | ---: | ---: |
| `gismu` | 1,342 | 1,333 | 9 | 0 |
| `cmavo` | 1,069 | 496 | 69 | 504 |

- **Pruned T5 Added Vocab Size (`gismu + cmavo >= 10`):** `1,829` tokens
- **Frequent `lujvo` (`>= 10`):** `386`

## 2. Zero-Occurrence `gismu` (Priority Targets for Ticket 0003)


## 3. Low-Frequency `gismu` (`1` to `min_freq - 1`)
`canpa` (9), `jansu` (9), `linto` (9), `mledi` (9), `plixa` (9), `rorci` (9), `skiji` (9), `sralo` (9), `tinsa` (9)

## 4. Zero-Occurrence `cmavo`
`a'acu'i`, `a'anai`, `a'enai`, `a'icu'i`, `a'inai`, `a'onai`, `a'ucu'i`, `a'unai`, `abu`, `aicu'i`, `ainai`, `aucu'i`, `aunai`, `ba'acu'i`, `ba'anai`, `ba'ucu'i`, `ba'unai`, `baba`, `baca'a`, `baca'o`, `bapu`, `be'ucu'i`, `be'unai`, `bi'e`, `bi'unai`, `biki'o`, `bimei`, `bimoi`, `bino`, `binono`, `binonovo`, `bu'ocu'i`, `bu'onai`, `caba'o`, `caca'a`, `caca'o`, `cajeba`, `capu'o`, `ci'iroi`, `ciki'o`, `cimei`, `cimoi`, `cino`, `cinono`, `ciroi`, `coico'o`, `cu'a`, `da'amoi`, `da'aremoi`, `da'inai`, `de'o`, `di'inai`, `do'anai`, `doido'u`, `du'emei`, `du'eroi`, `e'anai`, `e'enai`, `e'icu'i`, `e'inai`, `e'onai`, `e'ucu'i`, `e'unai`, `ebu`, `einai`, `enai`, `fe'eba'o`, `fe'eca'o`, `fe'eco'a`, `fe'eco'i`, `fe'emo'u`, `fe'enoroi`, `fe'epu'o`, `fe'eroroi`, `fe'eza'o`, `fi'inai`, `fo'i`, `foi`, `fu'a`, `fu'inai`, `fu'u`, `ga'icu'i`, `ga'inai`, `ga'o`, `ganai`, `ge'a`, `gi'enai`, `gi'onai`, `go'ira'o`, `gonai`, `gu'anai`, `gu'onai`, `i'anai`, `i'ecu'i`, `i'enai`, `i'inai`, `i'onai`, `i'unai`, `iacu'i`, `ianai`, `ibu`, `ienai`, `iinai`, `ija`, `ijanai`, `ije`, `ije'i`, `ijenai`, `ijo`, `ijonai`, `iju`, `inaja`, `ionai`, `iucu'i`, `iunai`, `ja'enai`, `jaica`, `jaigau`, `jaivi`, `je'enai`, `je'o`, `je'unai`, `jenai`, `ji'ima'u`, `ji'ini'u`, `jo'i`, `jo'o`, `joibu`, `jonai`, `ju'icu'i`, `ju'inai`, `ju'ocai`, `ju'ocu'i`, `ju'onai`, `ju'opei`, `ke'i`, `ke'unai`, `ki'anai`, `ki'enai`, `ki'unai`, `ku'e`, `la'anai`, `la'edi'u`, `la'i`, `lau`, `le'ocu'i`, `le'onai`, `ledo`, `leko'a`, `lemi`, `leta`, `leti`, `letu`, `leva`, `levi`, `levu`, `li'anai`, `lo'a`, `ma'o`, `mi'enai`, `mo'aroi`, `mo'ibe'a`, `mo'ibu'u`, `mo'ica'u`, `mo'idu'a`, `mo'ifa'a`, `mo'iga'u`, `mo'ine'a`, `mo'ine'i`, `mo'ine'u`, `mo'ini'a`, `mo'ipa'o`, `mo'ire'o`, `mo'iri'u`, `mo'iru'u`, `mo'ite'e`, `mo'iti'a`, `mo'ito'o`, `mo'ivu'a`, `mo'ize'o`, `mo'izo'a`, `mo'izo'i`, `mo'izu'a`, `mu'acu'i`, `mu'anai`, `mu'inai`, `mu'onai`, `muki'o`, `mumei`, `mumoi`, `muno`, `munono`, `na'a`, `na'efa'a`, `na'epu'i`, `na'onai`, `na'u`, `nagi'a`, `nago'i`, `naja` ... (+304 more)

## 5. Top 25 `lujvo` in Train Split
`sampla` (1637), `samru'e` (1430), `toljetnu` (538), `tolcitno` (423), `noltru` (334), `prulamdei` (320), `bavlamdei` (300), `jimtybancu` (297), `samcfila` (290), `datnyvau` (280), `jbobau` (275), `cabdei` (273), `spusku` (269), `dubjavme'a` (268), `kanjyjalge` (190), `javnynatfe` (186), `bregau` (184), `tolcliva` (168), `kricycenba` (144), `jbopre` (138), `tolcpacu` (136), `datnyporsi` (130), `datnyplatu` (129), `retsku` (120), `selru'a` (117)
