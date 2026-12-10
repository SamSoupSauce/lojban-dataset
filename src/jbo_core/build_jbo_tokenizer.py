#!/usr/bin/env python3
"""
Build a 2,048-token Lojban-only SentencePiece Unigram tokenizer for JboNativeLogicCore.

Reads Lojban text from `data/unified/*.parquet` (plus gismu wordlist),
locks all gismu and core structural cmavo as atomic tokens, and exports:
  - artifacts/jbo_tokenizer/jbo_2048.model
  - artifacts/jbo_tokenizer/jbo_2048.vocab
  - artifacts/jbo_tokenizer/tokenizer_manifest.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd
import sentencepiece as spm

# Core structural cmavo (articles, place tags, conversions, connectives, logic, imperatives, digits)
CORE_CMAVO: list[str] = [
    # Terminators & sentence separators
    ".i", "ku", "kei", "vau", "bois", "li'u", "lu", "be", "bei", "be'o",
    # Descriptors, relative clauses & abstractions
    "lo", "le", "la", "nu", "du'u", "ka", "ni", "si'o", "poi", "noi",
    # Place structure conversions & tags
    "se", "te", "ve", "xe", "fa", "fe", "fi", "fo", "fu",
    # Bridi & logical connectives / causality
    "cu", "gi'e", "gi'a", "gi'o", "gi'u", "je", "ja", "jo", "ju",
    "ganai", "gi", "ge", "go", "gu", "nagi'e", "ki'u", "ri'a", "mu'i", "ni'i",
    # Quantifiers, variables, imperatives & pro-sumti
    "ro", "su'o", "piro", "piso'a", "da", "de", "di", "zo'e", "ke'a",
    "ko", "ko'a", "ko'e", "ko'i", "ko'o", "ko'u",
    "mi", "do", "ti", "ta", "tu", "ri", "ra", "ru",
    # Tense, aspect, space & negation
    "pu", "ca", "ba", "co'a", "co'u", "mo'u", "za'o", "vi", "va", "vu",
    "na", "ja'a", "na'e", "no'e", "to'e", "po'o",
    # Numbers & math
    "li", "no", "pa", "re", "ci", "vo", "mu", "xa", "ze", "bi", "so",
    "pi", "su'i", "vu'u", "pi'i", "fe'i",
]

# Standard 5-letter Lojban gismu pattern: CVCCV or CCVCV
_C = r"[bcdfgjklmnprstvz]"
_V = r"[aeiou]"
GISMU_RE = re.compile(rf"^(?:{_C}{_V}{_C}{_C}{_V}|{_C}{_C}{_V}{_C}{_V})$")


def extract_lojban_sentences(parquet_dir: Path) -> list[str]:
    """Pull all unique Lojban strings from unified train/val/test Parquet splits."""
    sentences: set[str] = set()
    for pq_file in sorted(parquet_dir.glob("*.parquet")):
        df = pd.read_parquet(pq_file)
        if "direction" not in df.columns:
            continue

        en2jbo = df[df["direction"].isin(["en2jbo", "en2jbo_lex"])]["target_text"].dropna().astype(str)
        sentences.update(s.strip() for s in en2jbo if s.strip())

        jbo2en = df[df["direction"].isin(["jbo2en", "jbo2en_lex"])]["input_text"].dropna().astype(str)
        for s in jbo2en:
            cleaned = (
                s.removeprefix("translate Lojban to English:")
                .removeprefix("define Lojban word:")
                .strip()
            )
            if cleaned:
                sentences.add(cleaned)

    return sorted(sentences)


def collect_atomic_primitives(
    sentences: Iterable[str], gismu_list_path: Path | None = None
) -> list[str]:
    """
    Collect all gismu (from wordlist + corpus regex scan) and core cmavo
    to register as atomic user_defined_symbols in SentencePiece.
    """
    gismu_set: set[str] = set()

    if gismu_list_path and gismu_list_path.exists():
        for line in gismu_list_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            word = stripped.split()[0].lower()
            if GISMU_RE.match(word):
                gismu_set.add(word)

    for sent in sentences:
        for raw_tok in sent.lower().split():
            tok = raw_tok.strip(".,!?;:\"()[]")
            if GISMU_RE.match(tok):
                gismu_set.add(tok)

    seen: set[str] = set()
    atomic: list[str] = []
    for item in CORE_CMAVO + sorted(gismu_set):
        if item and item not in seen:
            seen.add(item)
            atomic.append(f"\u2581{item}")

    return atomic


def train_tokenizer(
    parquet_dir: Path,
    out_dir: Path,
    vocab_size: int = 2048,
    gismu_list_path: Path | None = None,
    extra_sentences: Iterable[str] = (),
) -> dict:
    """Train a 2,048-token Lojban SentencePiece Unigram tokenizer and write manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_txt = out_dir / "jbo_corpus.txt"
    model_prefix = out_dir / f"jbo_{vocab_size}"

    if gismu_list_path is not None:
        gismu_list_path = Path(gismu_list_path)

    sentences = extract_lojban_sentences(Path(parquet_dir))
    extra = [s.strip() for s in extra_sentences if s and s.strip()]
    if extra:
        sentences = sorted(set(sentences) | set(extra))
    if not sentences:
        raise RuntimeError(f"No Lojban sentences found in {parquet_dir}")

    corpus_txt.write_text("\n".join(sentences) + "\n", encoding="utf-8")
    atomic_symbols = collect_atomic_primitives(sentences, gismu_list_path)

    # Reserve 4 special tokens (<pad>=0, <unk>=1, <s>=2, </s>=3) + >=60 subword/char slots
    max_atomic = max(0, vocab_size - 64)
    if len(atomic_symbols) > max_atomic:
        atomic_symbols = atomic_symbols[:max_atomic]

    spm.SentencePieceTrainer.train(
        input=str(corpus_txt),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=1.0,
        normalization_rule_name="identity",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        user_defined_symbols=",".join(atomic_symbols),
        split_by_whitespace=True,
        byte_fallback=False,
        hard_vocab_limit=False,
    )

    sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")
    sample = "ganai lo spati cu pelxu .i lo djacu cu se pilno ki'u lo nu kurji"
    pieces = sp.encode_as_pieces(sample)
    ids = sp.encode_as_ids(sample)
    unk_count = sum(1 for tid in ids if tid == sp.unk_id())

    manifest = {
        "vocab_size": sp.get_piece_size(),
        "corpus_sentences": len(sentences),
        "gismu_list_path": str(gismu_list_path) if gismu_list_path else None,
        "atomic_primitives_locked": len(atomic_symbols),
        "subword_slots": sp.get_piece_size() - len(atomic_symbols) - 4,
        "special_ids": {"pad": 0, "unk": 1, "bos": 2, "eos": 3},
        "sample_text": sample,
        "sample_pieces": pieces,
        "sample_ids": ids,
        "sample_unk_count": unk_count,
    }
    (out_dir / "tokenizer_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"Trained Lojban tokenizer -> {model_prefix}.model")
    print(f"Total vocab: {manifest['vocab_size']} | Locked atomic tokens: {len(atomic_symbols)}")
    print(f"Sample pieces ({len(pieces)}, unk={unk_count}): {pieces}")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 2,048-token Lojban-only SentencePiece tokenizer.")
    parser.add_argument("--parquet-dir", type=Path, default=Path("data/unified"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/jbo_tokenizer"))
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--gismu-list", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    gismu_list = args.gismu_list
    if gismu_list is None:
        default_gismu = Path("data/cache/gismu.txt")
        if default_gismu.exists():
            gismu_list = default_gismu
    return train_tokenizer(
        parquet_dir=args.parquet_dir,
        out_dir=args.out_dir,
        vocab_size=args.vocab_size,
        gismu_list_path=gismu_list,
    )


if __name__ == "__main__":
    main()
