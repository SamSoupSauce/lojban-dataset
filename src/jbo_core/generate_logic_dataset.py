#!/usr/bin/env python3
"""
Generate deterministic, camxes.js-validated Lojban (premise, conclusion) pairs
across formal/propositional logic and Blueberry Farm-Bot world-model transitions.

Outputs:
  - data/lojban_logic/train.jsonl
  - data/lojban_logic/val.jsonl
  - data/lojban_logic/test.jsonl
  - data/lojban_logic/dataset_manifest.json
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import random
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python src/jbo_core/generate_logic_dataset.py`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval_flan_t5_lojban import validate_lojban_batch  # noqa: E402
from train_flan_t5_lojban import build_default_config  # noqa: E402

# Atomic propositions: (subject, selbri_pos, selbri_neg)
ATOMS: list[tuple[str, str, str]] = [
    ("lo spati", "crino", "na crino"),
    ("lo djacu", "sutra", "na sutra"),
    ("lo gerku", "bajra", "na bajra"),
    ("lo mlatu", "sipna", "na sipna"),
    ("lo solri", "gusni", "na gusni"),
    ("lo carvi", "farlu", "na farlu"),
    ("lo skami", "logji", "na logji"),
    ("lo cipni", "vofli", "na vofli"),
    ("lo finpe", "limna", "na limna"),
    ("lo tricu", "banro", "na banro"),
    ("lo pezli", "pelxu", "na pelxu"),
    ("lo tumla", "cilmo", "na cilmo"),
    ("lo vacri", "lenku", "na lenku"),
    ("lo glare", "mutce", "na mutce"),
    ("lo purdi", "xamgu", "na xamgu"),
    ("lo grute", "makcu", "na makcu"),
]

# Entities for syllogisms and spatial chains
SYLLOGISM_CLASSES: list[tuple[str, str, list[str]]] = [
    ("spati", "nitcu lo djacu", ["lo tricu", "lo xrula", "lo grute spati", "ti"]),
    ("danlu", "jmive", ["lo gerku", "lo mlatu", "lo cipni", "lo finpe"]),
    ("skami", "pilno lo nejni", ["ti", "ta", "lo logji skami", "lo tutci"]),
    ("grute", "se citka", ["lo badna", "lo plise", "ti", "ta"]),
    ("tutci", "sidju lo gunka", ["ti", "ta", "lo djacu tutci", "lo skami"]),
    ("pezli", "pagbu lo spati", ["ti", "ta", "lo crino pezli", "lo pelxu pezli"]),
]

SPATIAL_CHAINS: list[list[str]] = [
    ["lo djacu", "lo tansi", "lo purdi", "lo tumla"],
    ["lo pezli", "lo spati", "lo pa moi purdi", "lo bartu"],
    ["lo grute", "lo xrula", "lo re moi purdi", "lo zdani"],
    ["lo skami", "lo tutci", "lo nenri kumfa", "lo dinju"],
    ["lo cinki", "lo pezli", "lo tricu", "lo purdi"],
    ["lo cidja", "lo lanka", "lo marbi", "lo zdani"],
]

# 2-place and 3-place predicates for conversion equivalences (se / te)
TWO_PLACE_RELATIONS: list[tuple[str, str, str]] = [
    ("lo gerku", "zgana", "lo mlatu"),
    ("lo skami", "jitro", "lo djacu tutci"),
    ("lo prenu", "kurji", "lo spati"),
    ("lo djacu", "sidju", "lo tricu"),
    ("lo cipni", "klama", "lo tricu"),
    ("lo solri", "glare", "lo tumla"),
    ("lo cinki", "citka", "lo pezli"),
    ("lo nanmu", "finti", "lo skami"),
    ("lo ninmu", "cipra", "lo purdi"),
    ("lo spati", "nitcu", "lo djacu"),
    ("lo tutci", "bandu", "lo xrula"),
    ("lo logji", "rinka", "lo xamgu"),
]

THREE_PLACE_RELATIONS: list[tuple[str, str, str, str]] = [
    ("lo prenu", "dunda", "lo djacu", "lo spati"),
    ("lo skami", "benji", "lo notci", "lo nanmu"),
    ("lo ninmu", "cpacu", "lo grute", "lo tricu"),
    ("lo tutci", "vimcu", "lo cinki", "lo pezli"),
    ("lo nanmu", "punji", "lo xamgu tumla", "lo purdi"),
    ("lo skami", "sidju", "lo gunka", "lo nu cipra"),
]

# Farm-bot enclosure zones and sensor states
FARM_ZONES: list[str] = [
    "lo pa moi purdi",
    "lo re moi purdi",
    "lo ci moi purdi",
    "lo vo moi purdi",
    "lo mu moi purdi",
    "lo xa moi purdi",
    "lo nenri purdi",
    "lo bartu purdi",
    "lo stuna purdi",
    "lo stici purdi",
    "lo berti purdi",
    "lo snanu purdi",
]

FARM_MODIFIERS: list[str] = ["ca", "pu zi", "ba zi", "ca ti", "vi lo purdi"]


def _prop_pos(atom: tuple[str, str, str]) -> str:
    return f"{atom[0]} cu {atom[1]}"


def _prop_neg(atom: tuple[str, str, str]) -> str:
    return f"{atom[0]} cu {atom[2]}"


def generate_formal_logic_candidates(seed: int = 42, target_count: int = 1600) -> list[dict[str, str]]:
    """Generate diverse formal/propositional Lojban (premise, conclusion) candidates."""
    rng = random.Random(seed)
    candidates: list[dict[str, str]] = []

    atom_pairs = [(a, b) for a, b in itertools.permutations(ATOMS, 2) if a[0] != b[0]]
    rng.shuffle(atom_pairs)

    # 1. Modus ponens & Modus tollens
    for a, b in atom_pairs:
        p_pos, p_neg = _prop_pos(a), _prop_neg(a)
        q_pos, q_neg = _prop_pos(b), _prop_neg(b)
        candidates.append({
            "premise": f"ganai {p_pos} gi {q_pos} .i {p_pos}",
            "conclusion": q_pos,
            "domain": "formal_logic",
            "rule": "modus_ponens",
        })
        candidates.append({
            "premise": f"ganai {p_pos} gi {q_pos} .i {q_neg}",
            "conclusion": p_neg,
            "domain": "formal_logic",
            "rule": "modus_tollens",
        })

    # 2. Chained implication (hypothetical syllogism)
    atom_triples = list(itertools.islice(
        ((a, b, c) for a, b, c in itertools.permutations(ATOMS, 3) if len({a[0], b[0], c[0]}) == 3),
        360,
    ))
    for a, b, c in atom_triples:
        p, q, r = _prop_pos(a), _prop_pos(b), _prop_pos(c)
        candidates.append({
            "premise": f"ganai {p} gi {q} .i ganai {q} gi {r} .i {p}",
            "conclusion": r,
            "domain": "formal_logic",
            "rule": "chained_implication",
        })

    # 3. Conjunctive elimination & Disjunctive syllogism on shared subject
    selbris = ["crino", "sutra", "barda", "cmalu", "xamgu", "glare", "lenku", "cilmo", "sudga", "makcu", "pelxu"]
    subjects = ["lo spati", "lo djacu", "lo tumla", "lo pezli", "lo grute", "lo gerku", "lo skami", "lo tricu"]
    for subj in subjects:
        for b1, b2 in itertools.islice(itertools.permutations(selbris, 2), 40):
            candidates.append({
                "premise": f"{subj} cu {b1} gi'e {b2}",
                "conclusion": f"{subj} cu {b1}",
                "domain": "formal_logic",
                "rule": "conjunction_elim",
            })
            candidates.append({
                "premise": f"{subj} cu {b1} gi'a {b2} .i {subj} cu na {b1}",
                "conclusion": f"{subj} cu {b2}",
                "domain": "formal_logic",
                "rule": "disjunctive_syllogism",
            })

    # 4. Syllogistic universal instantiation
    for cls_gismu, pred, instances in SYLLOGISM_CLASSES:
        for inst in instances:
            candidates.append({
                "premise": f"ro lo {cls_gismu} cu {pred} .i {inst} cu {cls_gismu}",
                "conclusion": f"{inst} cu {pred}",
                "domain": "formal_logic",
                "rule": "universal_instantiation",
            })
            for mod in ["ca", "pu", "ba"]:
                candidates.append({
                    "premise": f"ro lo {cls_gismu} cu {pred} .i {inst} cu {mod} {cls_gismu}",
                    "conclusion": f"{inst} cu {pred}",
                    "domain": "formal_logic",
                    "rule": "universal_instantiation",
                })

    # 5. Transitive spatial & causal chains
    for chain in SPATIAL_CHAINS:
        for i in range(len(chain) - 2):
            a, b, c = chain[i], chain[i + 1], chain[i + 2]
            candidates.append({
                "premise": f"{a} cu nenri {b} .i {b} cu nenri {c}",
                "conclusion": f"{a} cu nenri {c}",
                "domain": "formal_logic",
                "rule": "transitive_spatial",
            })
    for a, b, c in atom_triples[:180]:
        p, q, r = _prop_pos(a), _prop_pos(b), _prop_pos(c)
        candidates.append({
            "premise": f"lo nu {p} cu rinka lo nu {q} .i lo nu {q} cu rinka lo nu {r}",
            "conclusion": f"lo nu {p} cu rinka lo nu {r}",
            "domain": "formal_logic",
            "rule": "transitive_causal",
        })

    # 6. Place conversions (se / te)
    for x1, rel, x2 in TWO_PLACE_RELATIONS:
        for t in ["", "ca ", "pu ", "ba "]:
            candidates.append({
                "premise": f"{x1} cu {t}{rel} {x2}",
                "conclusion": f"{x2} cu {t}se {rel} {x1}",
                "domain": "formal_logic",
                "rule": "place_conversion_se",
            })
            candidates.append({
                "premise": f"{x2} cu {t}se {rel} {x1}",
                "conclusion": f"{x1} cu {t}{rel} {x2}",
                "domain": "formal_logic",
                "rule": "place_conversion_se",
            })
    for x1, rel, x2, x3 in THREE_PLACE_RELATIONS:
        for t in ["", "ca ", "pu ", "ba "]:
            candidates.append({
                "premise": f"{x1} cu {t}{rel} {x2} {x3}",
                "conclusion": f"{x3} cu {t}te {rel} {x2} {x1}",
                "domain": "formal_logic",
                "rule": "place_conversion_te",
            })

    rng.shuffle(candidates)
    return candidates[:target_count]


def generate_farm_bot_candidates(seed: int = 42) -> list[dict[str, str]]:
    """Generate Blueberry Enclosure / Kanzis Farm-Bot Lojban world-model state transitions."""
    rng = random.Random(seed)
    candidates: list[dict[str, str]] = []

    scenarios: list[tuple[str, str, str]] = [
        (
            "irrigation_dry",
            "{mod} lo tumla be {zone} cu sudga .i lo spati cu nitcu lo djacu",
            "ko djacu lumci {zone}",
        ),
        (
            "irrigation_dry_rule",
            "ganai lo tumla be {zone} cu sudga gi ko djacu lumci {zone} .i {mod} lo tumla be {zone} cu sudga",
            "ko djacu lumci {zone}",
        ),
        (
            "irrigation_overwatered",
            "{mod} lo tumla be {zone} cu mutce cilmo .i lo djacu cu dukse",
            "ko na djacu punji {zone}",
        ),
        (
            "leaf_chlorosis",
            "{mod} lo pezli be {zone} cu pelxu .i lo spati cu bilma",
            "ko cipra lo tumla be {zone}",
        ),
        (
            "soil_ph_high_acid",
            "{mod} lo tumla be {zone} cu dukse slari .i lo spati cu na banro",
            "ko galfi lo tumla be {zone}",
        ),
        (
            "frost_protection",
            "{mod} lo vacri be {zone} cu mutce lenku .i lo lenku cu ckape lo spati",
            "ko bandu {zone} lo lenku",
        ),
        (
            "heat_mitigation",
            "{mod} lo vacri be {zone} cu mutce glare .i lo solri cu mutce gusni",
            "ko bandu {zone} lo glare",
        ),
        (
            "pest_removal",
            "{mod} lo cinki cu nenri {zone} gi'e citka lo pezli",
            "ko vimcu lo cinki {zone}",
        ),
        (
            "harvest_ripe",
            "{mod} lo grute be {zone} cu makcu gi'e xamgu",
            "ko cpacu lo grute {zone}",
        ),
        (
            "healthy_monitor",
            "{mod} lo spati be {zone} cu crino gi'e xamgu .i lo tumla cu xamgu cilmo",
            "ko zgana {zone} po'o",
        ),
        (
            "battery_recharge",
            "{mod} lo skami cu claxu lo nejni .i lo djacu tutci be {zone} cu na gunka",
            "ko klama lo nejni stuzi",
        ),
        (
            "tank_refill",
            "{mod} lo djacu tansi cu kunti .i {zone} cu nitcu lo djacu",
            "ko punji lo djacu lo tansi",
        ),
    ]

    # Generate variations with sensor modifiers + compound multi-clause readings
    extra_contexts = [
        "",
        " .i lo solri cu gusni",
        " .i lo vacri cu xamgu",
        " .i lo skami cu ca cipra",
        " .i ro lo spati cu vajni",
    ]
    for zone in FARM_ZONES:
        for mod in FARM_MODIFIERS:
            for rule_name, prem_tpl, conc_tpl in scenarios:
                for ctx in extra_contexts:
                    prem = (prem_tpl.format(zone=zone, mod=mod) + ctx).strip()
                    conc = conc_tpl.format(zone=zone, mod=mod).strip()
                    candidates.append({
                        "premise": prem,
                        "conclusion": conc,
                        "domain": "farm_bot",
                        "rule": rule_name,
                    })

    rng.shuffle(candidates)
    return candidates


def dedupe_and_validate_camxes(
    candidates: list[dict[str, str]],
    config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Deduplicate by normalized (premise, conclusion) and validate 100% via camxes.js."""
    cfg = config or build_default_config()
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, str]] = []
    for row in candidates:
        p = " ".join(row["premise"].strip().split())
        c = " ".join(row["conclusion"].strip().split())
        if not p or not c:
            continue
        sig = (p.lower(), c.lower())
        if sig in seen:
            continue
        seen.add(sig)
        unique.append({**row, "premise": p, "conclusion": c})

    all_premises = [r["premise"] for r in unique]
    all_conclusions = [r["conclusion"] for r in unique]
    prem_ok = validate_lojban_batch(all_premises, config=cfg)
    conc_ok = validate_lojban_batch(all_conclusions, config=cfg)

    clean: list[dict[str, str]] = []
    rejected = 0
    for row, p_ok, c_ok in zip(unique, prem_ok, conc_ok):
        if p_ok and c_ok:
            clean.append(row)
        else:
            rejected += 1

    stats = {
        "raw_candidates": len(candidates),
        "unique_candidates": len(unique),
        "camxes_valid_pairs": len(clean),
        "camxes_rejected_pairs": rejected,
    }
    return clean, stats


def split_zero_overlap(
    rows: list[dict[str, str]], seed: int = 42, val_frac: float = 0.1, test_frac: float = 0.1
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Stratified split by (domain, rule) guaranteeing zero normalized premise overlap."""
    rng = random.Random(seed)
    by_bucket: dict[tuple[str, str], list[dict[str, str]]] = collections.defaultdict(list)
    for row in rows:
        by_bucket[(row["domain"], row["rule"])].append(row)

    train: list[dict[str, str]] = []
    val: list[dict[str, str]] = []
    test: list[dict[str, str]] = []

    for bucket_rows in by_bucket.values():
        rng.shuffle(bucket_rows)
        n = len(bucket_rows)
        n_val = max(1, int(round(n * val_frac))) if n >= 10 else 0
        n_test = max(1, int(round(n * test_frac))) if n >= 10 else 0
        if n_val + n_test >= n:
            n_val = max(0, n // 5)
            n_test = max(0, n // 5)
        val.extend(bucket_rows[:n_val])
        test.extend(bucket_rows[n_val : n_val + n_test])
        train.extend(bucket_rows[n_val + n_test :])

    # Enforce strict zero normalized premise overlap across splits
    val_prems = {r["premise"].lower() for r in val}
    test_prems = {r["premise"].lower() for r in test} - val_prems
    test = [r for r in test if r["premise"].lower() in test_prems]
    eval_prems = val_prems | test_prems
    train = [r for r in train if r["premise"].lower() not in eval_prems]

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_logic_dataset(
    out_dir: Path = Path("data/lojban_logic"),
    seed: int = 42,
    formal_cap: int = 1600,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate, camxes-validate, split, and write Lojban logic dataset JSONLs."""
    formal = generate_formal_logic_candidates(seed=seed, target_count=formal_cap)
    farm = generate_farm_bot_candidates(seed=seed)
    clean, stats = dedupe_and_validate_camxes(formal + farm, config=config)

    train, val, test = split_zero_overlap(clean, seed=seed)
    out_dir = Path(out_dir)
    _write_jsonl(out_dir / "train.jsonl", train)
    _write_jsonl(out_dir / "val.jsonl", val)
    _write_jsonl(out_dir / "test.jsonl", test)

    domain_counts = dict(collections.Counter(r["domain"] for r in clean))
    rule_counts = dict(collections.Counter(r["rule"] for r in clean))
    manifest = {
        **stats,
        "camxes_pass_rate": round(100.0 * stats["camxes_valid_pairs"] / max(1, stats["unique_candidates"]), 2),
        "split_counts": {"train": len(train), "val": len(val), "test": len(test)},
        "domain_counts": domain_counts,
        "rule_counts": rule_counts,
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Generated Lojban logic dataset -> {out_dir} | "
        f"valid={stats['camxes_valid_pairs']}/{stats['unique_candidates']} ({manifest['camxes_pass_rate']}%) | "
        f"splits={manifest['split_counts']}"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate camxes-validated Lojban logic dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/lojban_logic"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--formal-cap", type=int, default=1600)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    return build_logic_dataset(out_dir=args.out_dir, seed=args.seed, formal_cap=args.formal_cap)


if __name__ == "__main__":
    main()
