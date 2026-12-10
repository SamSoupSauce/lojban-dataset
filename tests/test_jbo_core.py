"""Unit and integration tests for Ticket 0006 (`src/jbo_core`)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sentencepiece as spm
from flax import nnx

from src.jbo_core.build_jbo_tokenizer import (
    collect_atomic_primitives,
    extract_lojban_sentences,
    train_tokenizer,
)
from src.jbo_core.generate_logic_dataset import (
    dedupe_and_validate_camxes,
    generate_farm_bot_candidates,
    generate_formal_logic_candidates,
    split_zero_overlap,
)
from src.jbo_core.jbo_core import JboCoreConfig, JboNativeLogicCore, count_parameters
from src.jbo_core.train_and_export_jbo_core import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    encode_dataset,
    export_coral_int8_tflite,
    generate_lojban,
    train_step,
)


def _write_mini_parquet(pq_dir: Path) -> None:
    schema = pa.schema([
        ("input_text", pa.string()),
        ("target_text", pa.string()),
        ("direction", pa.string()),
        ("source", pa.string()),
        ("tier", pa.string()),
        ("category", pa.string()),
        ("difficulty", pa.string()),
    ])
    rows = [
        {
            "input_text": "translate English to Lojban: If the plant is yellow, use water.",
            "target_text": "ganai lo spati cu pelxu gi lo djacu cu se pilno",
            "direction": "en2jbo",
            "source": "unit",
            "tier": "tier_2_compound",
            "category": "logic",
            "difficulty": "medium",
        },
        {
            "input_text": "translate Lojban to English: .i lo gerku cu sutra bajra ki'u lo nu xamgu",
            "target_text": "The dog runs quickly because it is good.",
            "direction": "jbo2en",
            "source": "unit",
            "tier": "tier_1_simple",
            "category": "general",
            "difficulty": "easy",
        },
        {
            "input_text": "define Lojban word: klama",
            "target_text": "come/go",
            "direction": "jbo2en_lex",
            "source": "unit",
            "tier": "lexical_gloss",
            "category": "lex",
            "difficulty": "easy",
        },
    ]
    pq_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), pq_dir / "train.parquet")


def test_build_jbo_tokenizer_roundtrip_and_atomic_primitives(tmp_path: Path):
    pq_dir = tmp_path / "unified"
    _write_mini_parquet(pq_dir)
    sentences = extract_lojban_sentences(pq_dir)
    assert "ganai lo spati cu pelxu gi lo djacu cu se pilno" in sentences
    assert ".i lo gerku cu sutra bajra ki'u lo nu xamgu" in sentences
    assert "klama" in sentences

    gismu_txt = tmp_path / "gismu.txt"
    gismu_txt.write_text("00001 header line\nklama kla come\nspati spa plant\ndjacu dja water\npelxu pel yellow\n", encoding="utf-8")

    primitives = collect_atomic_primitives(sentences, gismu_txt)
    assert "\u2581klama" in primitives
    assert "\u2581.i" in primitives
    assert "\u2581ki'u" in primitives

    out_dir = tmp_path / "tok"
    manifest = train_tokenizer(
        parquet_dir=pq_dir,
        out_dir=out_dir,
        vocab_size=320,
        gismu_list_path=gismu_txt,
        extra_sentences=[
            "lo tumla cu sudga .i ko djacu lumci lo spati",
            "ro lo danlu cu jmive .i lo mlatu cu danlu",
        ],
    )
    sp = spm.SentencePieceProcessor(model_file=str(out_dir / "jbo_320.model"))
    assert manifest["vocab_size"] == sp.get_piece_size()

    sample = "ganai lo spati cu pelxu .i lo djacu cu se pilno ki'u lo nu klama"
    pieces = sp.encode_as_pieces(sample)
    ids = sp.encode_as_ids(sample)
    assert all(tid != sp.unk_id() for tid in ids)
    assert "\u2581.i" in pieces
    assert "\u2581ki'u" in pieces
    assert "\u2581spati" in pieces
    assert sp.decode_ids(ids) == sample


def test_jbo_core_prefix_causal_mask_and_forward_pass():
    cfg = JboCoreConfig()
    model = JboNativeLogicCore(cfg, rngs=nnx.Rngs(0))
    total_params = count_parameters(model)
    assert 3_000_000 <= total_params <= 6_000_000

    mask = np.asarray(model.build_prefix_causal_mask())[0, 0]  # (E+D, E+D)
    enc_len, dec_len = cfg.enc_len, cfg.dec_len
    assert mask.shape == (enc_len + dec_len, enc_len + dec_len)

    # Prefix tokens attend bidirectionally to all prefix tokens, never to decoder tokens
    assert np.all(mask[:enc_len, :enc_len])
    assert not np.any(mask[:enc_len, enc_len:])

    # Decoder tokens attend to all prefix tokens + causal decoder positions only
    assert np.all(mask[enc_len:, :enc_len])
    dec_to_dec = mask[enc_len:, enc_len:]
    assert np.array_equal(dec_to_dec, np.tril(np.ones((dec_len, dec_len), dtype=bool)))

    enc_ids = jnp.zeros((2, enc_len), dtype=jnp.int32)
    dec_ids = jnp.zeros((2, dec_len), dtype=jnp.int32)
    logits = model(enc_ids, dec_ids)
    assert logits.shape == (2, dec_len, cfg.vocab_size)
    assert bool(jnp.all(jnp.isfinite(logits)))


def test_logic_dataset_camxes_validation_and_zero_overlap(tmp_path: Path):
    formal = generate_formal_logic_candidates(seed=42, target_count=40)
    farm = generate_farm_bot_candidates(seed=42)[:40]
    mixed = formal + farm + [
        {
            "premise": "xyzzy invalid ??? bad lojban",
            "conclusion": "ko djacu lumci lo pa moi purdi",
            "domain": "bad",
            "rule": "bad",
        }
    ]
    clean, stats = dedupe_and_validate_camxes(mixed)
    assert stats["camxes_rejected_pairs"] >= 1
    assert all(r["domain"] in {"formal_logic", "farm_bot"} for r in clean)

    train, val, test = split_zero_overlap(clean, seed=42)
    tr_p = {r["premise"].lower() for r in train}
    va_p = {r["premise"].lower() for r in val}
    te_p = {r["premise"].lower() for r in test}
    assert len(tr_p & va_p) == 0
    assert len(tr_p & te_p) == 0
    assert len(va_p & te_p) == 0


def test_train_step_greedy_decode_and_tflite_guard(tmp_path: Path):
    pq_dir = tmp_path / "unified"
    _write_mini_parquet(pq_dir)
    tok_dir = tmp_path / "tok"
    train_tokenizer(
        parquet_dir=pq_dir,
        out_dir=tok_dir,
        vocab_size=256,
        extra_sentences=["lo spati cu crino .i ko djacu lumci lo spati"],
    )
    sp = spm.SentencePieceProcessor(model_file=str(tok_dir / "jbo_256.model"))

    cfg = JboCoreConfig(vocab_size=sp.get_piece_size(), d_model=32, n_heads=2, d_ff=64, enc_len=16, dec_len=8)
    model = JboNativeLogicCore(cfg, rngs=nnx.Rngs(1))
    optimizer = nnx.Optimizer(model, optax.adamw(1e-3), wrt=nnx.Param)

    pairs = [("lo spati cu crino", "ko djacu lumci lo spati")] * 4
    enc, dec_in, dec_tgt = encode_dataset(pairs, sp, cfg.enc_len, cfg.dec_len)
    assert dec_in[0, 0] == BOS_ID
    assert EOS_ID in dec_tgt[0]
    assert enc.shape == (4, cfg.enc_len)

    loss1, acc1 = train_step(model, optimizer, jnp.asarray(enc), jnp.asarray(dec_in), jnp.asarray(dec_tgt))
    loss2, _ = train_step(model, optimizer, jnp.asarray(enc), jnp.asarray(dec_in), jnp.asarray(dec_tgt))
    assert np.isfinite(float(loss1)) and np.isfinite(float(loss2))
    assert 0.0 <= float(acc1) <= 1.0

    decoded = generate_lojban(model, sp, enc[:2], cfg.dec_len)
    assert len(decoded) == 2 and all(isinstance(s, str) for s in decoded)

    with pytest.raises(RuntimeError, match="TensorFlow"):
        export_coral_int8_tflite(model, cfg, enc, dec_in, tmp_path / "out.tflite")
