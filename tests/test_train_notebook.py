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
    base_cfg["gradient_accumulation_steps"] = 2
    s1_full = build_args(base_cfg, stage=1)
    s2_full = build_args(base_cfg, stage=2)
    assert s1_full.warmup_steps == base_cfg["stage1_warmup_steps"]
    assert s2_full.label_smoothing_factor == 0.1
    assert s2_full.generation_max_length == 256
    assert s2_full.fp16 is False
    assert s2_full.gradient_accumulation_steps == 2
    assert s2_full.seed == 42


def test_verify_zero_leakage_and_token_length_stats():
    from datasets import Dataset, DatasetDict
    from train_flan_t5_lojban import compute_token_length_stats, verify_zero_leakage

    clean = DatasetDict({
        "train": Dataset.from_list([{"input_text": "translate English to Lojban: hello", "target_text": "coi"}]),
        "validation": Dataset.from_list([{"input_text": "translate English to Lojban: dog", "target_text": "gerku"}]),
        "test": Dataset.from_list([{"input_text": "translate English to Lojban: cat", "target_text": "mlatu"}]),
    })
    assert verify_zero_leakage(clean) == {"train_val": 0, "train_test": 0, "val_test": 0}

    leaked = DatasetDict({
        "train": clean["train"],
        "validation": clean["validation"],
        "test": Dataset.from_list([{"input_text": "translate English to Lojban: HELLO", "target_text": "coi"}]),
    })
    with pytest.raises(ValueError, match="Split leakage"):
        verify_zero_leakage(leaked)

    class _DummyTok:
        def __call__(self, texts=None, text_target=None, truncation=False):
            items = text_target if text_target is not None else texts
            return {"input_ids": [[1] * max(1, len(s.split())) for s in items]}

    stats = compute_token_length_stats(clean, _DummyTok(), max_length=2)
    assert stats["train"]["source_p99"] >= 5
    assert stats["train"]["source_over_cap"] == 1
    assert stats["test"]["target_over_cap"] == 0


def test_evaluate_model_separates_sentences_and_lexical_and_dumps_errors(tmp_path, monkeypatch):
    import torch
    from datasets import Dataset
    import eval_flan_t5_lojban as ev

    rows = [
        {
            "input_text": "translate English to Lojban: The dog runs.",
            "target_text": "lo gerku cu bajra",
            "direction": "en2jbo",
            "tier": "tier_1_simple",
            "source": "unit",
        },
        {
            "input_text": "translate English to Lojban: Bad syntax test.",
            "target_text": "mi klama",
            "direction": "en2jbo",
            "tier": "tier_2_compound",
            "source": "unit",
        },
        {
            "input_text": "Lojban word for: go",
            "target_text": "klama",
            "direction": "en2jbo",
            "tier": "tier_0_lexical",
            "source": "unit",
        },
        {
            "input_text": "translate Lojban to English: coi",
            "target_text": "Hello.",
            "direction": "jbo2en",
            "tier": "tier_3_reasoning",
            "source": "unit",
        },
    ]
    fake_preds = ["lo gerku cu bajra", "invalid xzzqqq ???", "klama", "Hello."]

    class _FakeModel:
        def parameters(self):
            return iter([torch.zeros(1)])

        def eval(self):
            return self

    class _FakeTok:
        pass

    monkeypatch.setattr(ev, "generate_batch_predictions", lambda *a, **kw: fake_preds)
    monkeypatch.setattr(
        ev,
        "validate_lojban_batch",
        lambda sents, config=None, batch_size=350: [s in {"lo gerku cu bajra", "klama"} for s in sents],
    )

    cfg = {
        "max_length": 256,
        "batch_size": 4,
        "node_bin": "node",
        "ilmentufa_dir": tmp_path,
        "eval_camxes_sample": 0,
        "eval_rerank_sample": 0,
    }
    err_path = tmp_path / "eval_ungrammatical.jsonl"
    report = ev.evaluate_model(_FakeModel(), _FakeTok(), Dataset.from_list(rows), config=cfg, ungrammatical_path=err_path)

    assert set(report["by_direction"].keys()) == {"en2jbo", "jbo2en"}
    assert set(report["by_tier"].keys()) == {"tier_0_lexical", "tier_1_simple", "tier_2_compound", "tier_3_reasoning"}
    assert "sacrebleu" in report["by_direction"]["en2jbo"]
    assert "chrf++" in report["by_direction"]["en2jbo"]
    # Full sentences: 2 rows, 1 valid -> 50.0%; lexical row excluded from sentence KPI
    assert report["camxes_sentences"]["n"] == 2
    assert report["camxes_sentences"]["greedy_valid"] == 1
    assert report["camxes_sentences"]["greedy_pass_rate"] == 50.0
    assert report["lexical_en2jbo"]["n"] == 1
    assert report["lexical_en2jbo"]["exact_match"] == 1

    dumped = [json.loads(line) for line in err_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(dumped) == 1
    assert dumped[0]["prediction"] == "invalid xzzqqq ???"

    md_path = ev.write_eval_report(
        tmp_path / "EVAL_REPORT.md",
        report,
        [{"direction": "en2jbo", "input": "Hello", "output": "coi", "camxes_valid": True, "beam_rank": 1}],
        run_metadata={"smoke_test": True},
        artifact_dir=tmp_path / "artifact",
        ungrammatical_path=err_path,
    )
    md_text = md_path.read_text(encoding="utf-8")
    assert "tier_3_reasoning" in md_text and "50.00%" in md_text
