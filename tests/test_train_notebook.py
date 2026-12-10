import json
from pathlib import Path
import nbformat as nbf
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture(scope="module")
def train_ns():
    """Load all function/class definitions from Train_Flan_T5_Lojban.ipynb."""
    nb = nbf.read("Train_Flan_T5_Lojban.ipynb", as_version=4)
    ns = {"_DEFINITIONS_ONLY": True}
    for cell in nb.cells:
        if cell.cell_type == "code":
            exec(compile(cell.source, "<Train_Flan_T5_Lojban.ipynb>", "exec"), ns)
    return ns


def test_collect_active_lojban_tokens_pruned_and_dot_prefixed(train_ns, tmp_path):
    collect_fn = train_ns["collect_active_lojban_tokens"]
    vocab_file = tmp_path / "active_vocab.json"
    vocab_file.write_text(
        json.dumps({
            "min_freq": 10,
            "active_gismu": ["klama", "zdani"],
            "active_cmavo": ["i", "ui", "ki'u"],
            "active_lujvo": ["sampla"],
        }),
        encoding="utf-8",
    )
    pieces = collect_fn({"active_vocab_path": vocab_file, "vocab_min_freq": 10})
    assert "\u2581klama" in pieces
    assert "\u2581sampla" in pieces
    assert "\u2581ki'u" in pieces
    assert "\u2581.i" in pieces
    assert "\u2581.ui" in pieces
    assert "\u2581.klama" not in pieces  # gismu should NOT get dot-prefix


def test_load_unified_dataset_local_parquet_fallback(train_ns, tmp_path):
    load_fn = train_ns["load_unified_dataset"]
    schema = pa.schema([
        ("input_text", pa.string()),
        ("target_text", pa.string()),
        ("direction", pa.string()),
        ("source", pa.string()),
        ("tier", pa.string()),
        ("category", pa.string()),
        ("difficulty", pa.string()),
    ])
    sample_rows = [
        {"input_text": "translate English to Lojban: Hello.", "target_text": "coi", "direction": "en2jbo", "source": "korpora", "tier": "tier_0_lexical", "category": "c", "difficulty": ""},
        {"input_text": "translate Lojban to English: coi", "target_text": "Hello.", "direction": "jbo2en", "source": "korpora", "tier": "tier_0_lexical", "category": "c", "difficulty": ""},
    ]
    for name in ["train", "validation", "test"]:
        pq.write_table(pa.Table.from_pylist(sample_rows, schema=schema), tmp_path / f"{name}.parquet")

    cfg = {
        "data_source": "hf",
        "hf_dataset_repo": "nonexistent-user/nonexistent-lojban-dataset-xyz",
        "local_parquet_dir": tmp_path,
        "smoke_test": False,
    }
    ds = load_fn(cfg)
    assert len(ds["train"]) == 2 and len(ds["validation"]) == 2 and len(ds["test"]) == 2


def test_build_training_args_stage1_and_stage2(train_ns, tmp_path):
    build_args = train_ns["build_training_args"]
    base_cfg = dict(train_ns["CONFIG"])
    base_cfg.update({
        "stage1_dir": tmp_path / "s1",
        "stage2_dir": tmp_path / "s2",
        "smoke_test": True,
        "batch_size": 2,
    })
    s1 = build_args(base_cfg, stage=1)
    s2 = build_args(base_cfg, stage=2)
    assert s1.max_steps == 2 and s2.max_steps == 2

    base_cfg["smoke_test"] = False
    base_cfg["batch_size"] = 16
    s1_full = build_args(base_cfg, stage=1)
    s2_full = build_args(base_cfg, stage=2)
    assert s1_full.warmup_steps == base_cfg["stage1_warmup_steps"]
    assert s2_full.label_smoothing_factor == 0.1
    assert s2_full.generation_max_length == 256
