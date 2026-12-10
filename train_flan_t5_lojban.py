"""Two-stage Flan-T5-small training pipeline for bidirectional English <-> Lojban."""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
import torch
from datasets import Dataset, DatasetDict, load_dataset
from sentencepiece import sentencepiece_model_pb2 as sp_pb2_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    T5Tokenizer,
    set_seed as hf_set_seed,
)

VOWEL_INITIAL_CMAVO = re.compile(r"^[aeiouy]")
EN_SENTENCE_PREFIX = "translate English to Lojban: "
JBO_SENTENCE_PREFIX = "translate Lojban to English: "
EN_LEXICAL_PREFIX = "Lojban word for: "
JBO_LEXICAL_PREFIX = "define Lojban word: "


def _is_kaggle() -> bool:
    return Path("/kaggle/working").exists()


def _is_colab() -> bool:
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_base_dir() -> Path:
    """Resolve writable base working directory for Kaggle, Colab, or local runs."""
    if _is_kaggle():
        return Path("/kaggle/working")
    if _is_colab() and Path("/content").exists():
        return Path("/content")
    return Path.cwd()


def resolve_local_parquet_dir(base_dir: Path) -> Path | None:
    """Locate unified train/validation/test Parquet directory if present."""
    env_dir = os.environ.get("T5_LOCAL_PARQUET_DIR")
    candidates = ([Path(env_dir)] if env_dir else []) + [
        base_dir / "data" / "unified",
        Path.cwd() / "data" / "unified",
        Path("/kaggle/input/lojban-bidirectional"),
    ]
    candidates += [Path(p).parent for p in glob.glob("/kaggle/input/**/train.parquet", recursive=True)]
    for cand in candidates:
        if (
            (cand / "train.parquet").exists()
            and (cand / "validation.parquet").exists()
            and (cand / "test.parquet").exists()
        ):
            return cand.resolve()
    return None


def resolve_node_bin() -> str | None:
    """Locate Node.js binary for camxes.js validation."""
    env_node = os.environ.get("NODE_BIN")
    if env_node and Path(env_node).exists():
        return env_node
    on_path = shutil.which("node") or shutil.which("nodejs")
    if on_path:
        return on_path
    for cand in [
        *glob.glob(str(Path.home() / "AppData/Local/hermes/tools/node-*/node.exe")),
        *glob.glob(str(Path.home() / "AppData/Local/Author Software/nvm/*/node.exe")),
        r"C:\Program Files\nodejs\node.exe",
    ]:
        if Path(cand).exists():
            return cand
    return None


def resolve_ilmentufa_dir(base_dir: Path, auto_clone: bool = False) -> Path | None:
    """Locate ilmentufa directory containing camxes.js, optionally cloning on cloud."""
    env_dir = os.environ.get("ILMENTUFA_DIR")
    for cand in ([Path(env_dir)] if env_dir else []) + [
        base_dir / "ilmentufa",
        Path.cwd() / "ilmentufa",
        Path("/kaggle/working/ilmentufa"),
        Path("/content/ilmentufa"),
    ]:
        if (cand / "camxes.js").exists():
            return cand.resolve()
    if auto_clone:
        target = base_dir / "ilmentufa"
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/lojban/ilmentufa.git", str(target)],
            check=True,
        )
        return target.resolve()
    return None


def build_default_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build default portable training configuration aligned with Ticket 0004/0005."""
    in_kaggle = _is_kaggle()
    in_colab = _is_colab()
    base_dir = resolve_base_dir()
    smoke_test = os.environ.get("T5_SMOKE_TEST", "0") == "1"
    parquet_dir = resolve_local_parquet_dir(base_dir)
    has_cuda = torch.cuda.is_available()

    if smoke_test:
        batch_size = 4
        grad_accum = 1
    elif has_cuda:
        batch_size = 16
        grad_accum = 2  # effective batch size = 32
    else:
        batch_size = 8
        grad_accum = 4  # effective batch size = 32

    active_vocab = (
        parquet_dir / "active_vocab.json"
        if parquet_dir and (parquet_dir / "active_vocab.json").exists()
        else Path.cwd() / "data" / "unified" / "active_vocab.json"
    )
    artifact_dir = Path(
        os.environ.get(
            "T5_OUTPUT_DIR",
            str(base_dir / "artifacts" / "flan-t5-small-lojban-v2"),
        )
    )

    cfg: dict[str, Any] = {
        "in_kaggle": in_kaggle,
        "in_colab": in_colab,
        "base_dir": base_dir,
        "smoke_test": smoke_test,
        "model_name": os.environ.get("T5_MODEL_NAME", "google/flan-t5-small"),
        "data_source": os.environ.get("T5_DATA_SOURCE", "hf"),
        "hf_dataset_repo": os.environ.get("T5_HF_DATASET_REPO", "SamSoupSauce/lojban-bidirectional"),
        "local_parquet_dir": parquet_dir,
        "active_vocab_path": active_vocab,
        "vocab_min_freq": int(os.environ.get("T5_VOCAB_MIN_FREQ", "10")),
        "max_length": int(os.environ.get("T5_MAX_LENGTH", "256")),
        "seed": int(os.environ.get("T5_SEED", "42")),
        # Stage 1: Frozen-backbone embedding + lm_head warmup
        "stage1_epochs": 1,
        "stage1_lr": 5e-4,
        "stage1_warmup_steps": 100,
        # Stage 2: Full fine-tuning
        "stage2_epochs": 6,
        "stage2_lr": 2e-4,
        "stage2_warmup_steps": 300,
        "early_stopping_patience": 3,
        "weight_decay": 0.01,
        "label_smoothing_factor": 0.1,
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "smoke_train_rows": 64,
        "smoke_eval_rows": 32,
        "smoke_max_steps": 2,
        # Outputs & camxes
        "tokenizer_dir": base_dir / ("tmp_smoke_tokenizer" if smoke_test else "lojban-flan-t5-tokenizer"),
        "stage1_dir": base_dir / ("tmp_smoke_stage1" if smoke_test else "flan-t5-lojban-stage1"),
        "stage2_dir": base_dir / ("tmp_smoke_stage2" if smoke_test else "flan-t5-lojban-stage2"),
        "final_dir": artifact_dir,
        "node_bin": resolve_node_bin(),
        "ilmentufa_dir": resolve_ilmentufa_dir(base_dir, auto_clone=(in_kaggle or in_colab) and not smoke_test),
        "eval_camxes_sample": 16 if smoke_test else 0,  # 0 = validate all full-sentence test rows
        "eval_rerank_sample": 8 if smoke_test else 200,
    }
    if overrides:
        cfg.update(overrides)
    return cfg


CONFIG = build_default_config()


def set_deterministic_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, PyTorch, and Hugging Face Transformers."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)


def _slice_balanced_smoke(ds_dict: DatasetDict, n_train: int = 64, n_eval: int = 32) -> DatasetDict:
    """Select a stratified smoke slice covering both directions and all tiers."""

    def _pick(split: Dataset, k: int) -> Dataset:
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        for row in split:
            key = (str(row.get("direction", "")), str(row.get("tier", "")))
            if len(buckets[key]) < max(2, k // 4):
                buckets[key].append(row)
        picked: list[dict[str, Any]] = []
        keys = sorted(buckets.keys())
        idx = 0
        while len(picked) < k and any(buckets[b] for b in keys):
            b = keys[idx % len(keys)]
            if buckets[b]:
                picked.append(buckets[b].pop(0))
            idx += 1
        if len(picked) < min(k, len(split)):
            seen = {(r["input_text"], r["target_text"]) for r in picked}
            for row in split:
                sig = (row["input_text"], row["target_text"])
                if sig not in seen:
                    picked.append(row)
                    seen.add(sig)
                if len(picked) >= k:
                    break
        return Dataset.from_list(picked[:k])

    return DatasetDict(
        {
            "train": _pick(ds_dict["train"], n_train),
            "validation": _pick(ds_dict["validation"], n_eval),
            "test": _pick(ds_dict["test"], n_eval),
        }
    )


def verify_zero_leakage(ds_dict: DatasetDict) -> dict[str, int]:
    """Verify zero exact normalized (input_text, target_text) leakage across splits."""

    def _norm_pairs(split: Dataset) -> set[tuple[str, str]]:
        return {
            (
                " ".join(str(r["input_text"]).lower().split()),
                " ".join(str(r["target_text"]).lower().split()),
            )
            for r in split
        }

    tr = _norm_pairs(ds_dict["train"])
    va = _norm_pairs(ds_dict["validation"])
    te = _norm_pairs(ds_dict["test"])
    overlaps = {
        "train_val": len(tr & va),
        "train_test": len(tr & te),
        "val_test": len(va & te),
    }
    if any(overlaps.values()):
        raise ValueError(f"Split leakage detected across dataset splits: {overlaps}")
    return overlaps


def load_unified_dataset(config: dict[str, Any] = CONFIG, check_leakage: bool = False) -> DatasetDict:
    """Load unified bidirectional splits from Hugging Face or local Parquet fallback."""
    ds_dict = None
    if config.get("data_source") == "hf":
        try:
            print(f"Loading HuggingFace dataset: {config['hf_dataset_repo']} ...")
            ds_dict = load_dataset(config["hf_dataset_repo"])
        except Exception as exc:
            print(f"HF load_dataset fallback triggered ({exc}); checking local Parquet...")

    if ds_dict is None:
        pdir = config.get("local_parquet_dir")
        if pdir is None or not Path(pdir).exists():
            raise FileNotFoundError(
                "Could not load dataset from HuggingFace or local Parquet. "
                "Set T5_HF_DATASET_REPO or T5_LOCAL_PARQUET_DIR."
            )
        pdir = Path(pdir)
        print(f"Loading local Parquet splits from: {pdir}")
        ds_dict = load_dataset(
            "parquet",
            data_files={
                "train": str(pdir / "train.parquet"),
                "validation": str(pdir / "validation.parquet"),
                "test": str(pdir / "test.parquet"),
            },
        )

    if check_leakage:
        verify_zero_leakage(ds_dict)

    if config.get("smoke_test"):
        ds_dict = _slice_balanced_smoke(
            ds_dict,
            n_train=int(config.get("smoke_train_rows", 64)),
            n_eval=int(config.get("smoke_eval_rows", 32)),
        )
    return ds_dict


def collect_active_lojban_tokens(config: dict[str, Any], train_ds: Dataset | None = None) -> list[str]:
    """Load >= min_freq active gismu/cmavo/lujvo (no standalone rafsi, no ultra-rare tokens)."""
    vocab_path = Path(config["active_vocab_path"]) if config.get("active_vocab_path") else None
    gismu: list[str] = []
    cmavo: list[str] = []
    lujvo: list[str] = []

    if vocab_path and vocab_path.exists():
        payload = json.loads(vocab_path.read_text(encoding="utf-8"))
        gismu = list(payload.get("active_gismu", []))
        cmavo = list(payload.get("active_cmavo", []))
        lujvo = list(payload.get("active_lujvo", []))
    elif train_ds is not None:
        min_freq = int(config.get("vocab_min_freq", 10))
        word_counts: collections.Counter[str] = collections.Counter()
        for row in train_ds:
            if row.get("direction") == "jbo2en":
                txt = row["input_text"].replace(JBO_SENTENCE_PREFIX, "", 1).replace(JBO_LEXICAL_PREFIX, "", 1)
                for tok in re.findall(r"[a-z']+", txt.lower()):
                    word_counts[tok] += 1
        gismu = sorted(w for w, c in word_counts.items() if c >= min_freq)
    else:
        raise FileNotFoundError("active_vocab.json not found and train_ds not provided.")

    cmavo_set = set(cmavo)
    tokens = set(gismu) | cmavo_set | set(lujvo)
    pieces: set[str] = set()
    for word in tokens:
        w = word.strip()
        if not w:
            continue
        pieces.add(f"\u2581{w}")
        if w in cmavo_set and VOWEL_INITIAL_CMAVO.match(w):
            pieces.add(f"\u2581.{w}")
    return sorted(pieces)


def build_extended_tokenizer_and_model(
    model_name: str, native_pieces: list[str], save_dir: Path
) -> tuple[Any, Any, int]:
    """Extend SentencePiece vocabulary with pruned Lojban pieces and resize embeddings."""
    base_tok = T5Tokenizer.from_pretrained(model_name)
    proto = sp_pb2_model.ModelProto()
    with open(base_tok.vocab_file, "rb") as f:
        proto.ParseFromString(f.read())

    existing = {p.piece for p in proto.pieces}
    added = 0
    for piece in native_pieces:
        if piece not in existing:
            sp_item = sp_pb2_model.ModelProto().SentencePiece()
            sp_item.piece = piece
            sp_item.score = -5.0
            proto.pieces.append(sp_item)
            existing.add(piece)
            added += 1

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    base_tok.save_pretrained(str(save_dir))
    with open(save_dir / "spiece.model", "wb") as f:
        f.write(proto.SerializeToString())

    stale_json = save_dir / "tokenizer.json"
    if stale_json.exists():
        stale_json.unlink()

    tokenizer = AutoTokenizer.from_pretrained(str(save_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.resize_token_embeddings(len(tokenizer))
    return tokenizer, model, added


def compute_token_length_stats(
    ds_dict: DatasetDict, tokenizer: Any, max_length: int = 256, sample_cap: int = 25000
) -> dict[str, dict[str, Any]]:
    """Measure and log token-length percentiles (including p99) before truncation."""
    stats: dict[str, dict[str, Any]] = {}
    for split_name in ["train", "validation", "test"]:
        split = ds_dict[split_name]
        if len(split) > sample_cap:
            step = max(1, len(split) // sample_cap)
            subset = split.select(range(0, len(split), step))[:sample_cap]
            inputs = list(subset["input_text"])
            targets = list(subset["target_text"])
        else:
            inputs = list(split["input_text"])
            targets = list(split["target_text"])

        src_lens = [len(ids) for ids in tokenizer(inputs, truncation=False)["input_ids"]]
        tgt_lens = [len(ids) for ids in tokenizer(text_target=targets, truncation=False)["input_ids"]]

        src_arr = np.array(src_lens, dtype=np.int32)
        tgt_arr = np.array(tgt_lens, dtype=np.int32)
        stats[split_name] = {
            "n_measured": len(inputs),
            "source_p50": int(np.percentile(src_arr, 50)),
            "source_p95": int(np.percentile(src_arr, 95)),
            "source_p99": int(np.percentile(src_arr, 99)),
            "source_max": int(src_arr.max()) if len(src_arr) else 0,
            "source_over_cap": int((src_arr > max_length).sum()),
            "target_p50": int(np.percentile(tgt_arr, 50)),
            "target_p95": int(np.percentile(tgt_arr, 95)),
            "target_p99": int(np.percentile(tgt_arr, 99)),
            "target_max": int(tgt_arr.max()) if len(tgt_arr) else 0,
            "target_over_cap": int((tgt_arr > max_length).sum()),
        }
        s = stats[split_name]
        print(
            f"  [Token Lengths:{split_name}] n={s['n_measured']:,} | "
            f"src p95={s['source_p95']} p99={s['source_p99']} max={s['source_max']} (>cap={s['source_over_cap']}) | "
            f"tgt p95={s['target_p95']} p99={s['target_p99']} max={s['target_max']} (>cap={s['target_over_cap']})"
        )
    return stats


def make_preprocess_fn(tok: Any, max_length: int = 256):
    """Build Hugging Face map preprocessing function for Seq2Seq tokenization."""

    def preprocess_function(examples: dict[str, list[str]]) -> dict[str, Any]:
        model_inputs = tok(
            examples["input_text"],
            max_length=max_length,
            truncation=True,
        )
        labels = tok(
            text_target=examples["target_text"],
            max_length=max_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return preprocess_function


def make_compute_metrics(tok: Any):
    """Build Seq2SeqTrainer compute_metrics callback returning chrF++ and sacreBLEU."""

    def compute_metrics(eval_preds: tuple[Any, Any]) -> dict[str, float]:
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tok.pad_token_id)
        labels = np.where(labels != -100, labels, tok.pad_token_id)
        decoded_preds = tok.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tok.batch_decode(labels, skip_special_tokens=True)
        chrf = sacrebleu.corpus_chrf(decoded_preds, [decoded_labels], word_order=2)
        bleu = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels])
        return {"chrf++": round(chrf.score, 2), "sacrebleu": round(bleu.score, 2)}

    return compute_metrics


def build_training_args(config: dict[str, Any], stage: int) -> Seq2SeqTrainingArguments:
    """Build Stage 1 (embedding warmup) or Stage 2 (full fine-tune) Seq2SeqTrainingArguments."""
    smoke = bool(config.get("smoke_test"))
    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    bs = int(config["batch_size"])
    grad_accum = 1 if smoke else int(config.get("gradient_accumulation_steps", 1))
    seed = int(config.get("seed", 42))
    smoke_steps = int(config.get("smoke_max_steps", 2))

    if stage == 1:
        return Seq2SeqTrainingArguments(
            output_dir=str(config["stage1_dir"]),
            num_train_epochs=1 if smoke else int(config["stage1_epochs"]),
            max_steps=smoke_steps if smoke else -1,
            per_device_train_batch_size=bs,
            per_device_eval_batch_size=bs,
            gradient_accumulation_steps=grad_accum,
            learning_rate=float(config["stage1_lr"]),
            warmup_steps=0 if smoke else int(config["stage1_warmup_steps"]),
            logging_steps=1 if smoke else 200,
            eval_strategy="no" if smoke else "epoch",
            save_strategy="no",
            predict_with_generate=not smoke,
            generation_max_length=int(config["max_length"]),
            fp16=False,
            bf16=use_bf16,
            use_cpu=not torch.cuda.is_available(),
            seed=seed,
            data_seed=seed,
            report_to="none",
        )

    return Seq2SeqTrainingArguments(
        output_dir=str(config["stage2_dir"]),
        num_train_epochs=1 if smoke else int(config["stage2_epochs"]),
        max_steps=smoke_steps if smoke else -1,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(config["stage2_lr"]),
        lr_scheduler_type="cosine",
        warmup_steps=0 if smoke else int(config["stage2_warmup_steps"]),
        weight_decay=float(config["weight_decay"]),
        label_smoothing_factor=float(config["label_smoothing_factor"]),
        logging_steps=1 if smoke else 250,
        eval_strategy="no" if smoke else "epoch",
        save_strategy="no" if smoke else "epoch",
        save_total_limit=2,
        load_best_model_at_end=not smoke,
        metric_for_best_model="chrf++",
        greater_is_better=True,
        predict_with_generate=not smoke,
        generation_max_length=int(config["max_length"]),
        fp16=False,
        bf16=use_bf16,
        use_cpu=not torch.cuda.is_available(),
        seed=seed,
        data_seed=seed,
        report_to="none",
    )


def _assert_finite_losses(log_history: list[dict[str, Any]], stage_name: str) -> None:
    for entry in log_history:
        for key in ("loss", "eval_loss"):
            if key in entry:
                val = float(entry[key])
                if not math.isfinite(val):
                    raise RuntimeError(f"Non-finite {key}={val} detected in {stage_name}: {entry}")


def run_two_stage_training(
    model: Any,
    tokenizer: Any,
    tokenized_ds: DatasetDict,
    data_collator: DataCollatorForSeq2Seq,
    compute_metrics_fn: Any,
    config: dict[str, Any],
    token_stats: dict[str, Any] | None = None,
    split_counts: dict[str, int] | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Run Stage 1 embedding warmup and Stage 2 full fine-tuning, exporting artifacts."""
    smoke = bool(config.get("smoke_test"))

    # Stage 1: Freeze transformer backbone; warm up shared embeddings + lm_head
    for name, param in model.named_parameters():
        param.requires_grad = ("shared" in name) or ("lm_head" in name) or ("embed_tokens" in name)
    s1_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Stage 1] Trainable embedding/head params: {s1_trainable:,}")

    s1_args = build_training_args(config, stage=1)
    trainer_s1 = Seq2SeqTrainer(
        model=model,
        args=s1_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
    )
    s1_out = trainer_s1.train()
    _assert_finite_losses(trainer_s1.state.log_history, "Stage 1")

    # Stage 2: Unfreeze all parameters for full fine-tuning
    for param in model.parameters():
        param.requires_grad = True
    s2_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Stage 2] Trainable full-model params: {s2_trainable:,}")

    s2_args = build_training_args(config, stage=2)
    callbacks = []
    if not smoke and int(config.get("early_stopping_patience", 0)) > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=int(config["early_stopping_patience"])))

    trainer_s2 = Seq2SeqTrainer(
        model=model,
        args=s2_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        callbacks=callbacks,
    )
    s2_out = trainer_s2.train()
    _assert_finite_losses(trainer_s2.state.log_history, "Stage 2")

    final_dir = Path(config["final_dir"])
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer_s2.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    (final_dir / "training_args.json").write_text(s2_args.to_json_string(), encoding="utf-8")

    metadata = {
        "model_name": config["model_name"],
        "vocab_size": len(tokenizer),
        "smoke_test": smoke,
        "seed": int(config.get("seed", 42)),
        "max_length": int(config["max_length"]),
        "batch_size": int(config["batch_size"]),
        "gradient_accumulation_steps": int(s2_args.gradient_accumulation_steps),
        "effective_batch_size": int(config["batch_size"]) * int(s2_args.gradient_accumulation_steps),
        "stage1_lr": float(config["stage1_lr"]),
        "stage1_epochs": int(s1_args.num_train_epochs),
        "stage1_warmup_steps": int(s1_args.warmup_steps),
        "stage1_trainable_params": s1_trainable,
        "stage1_train_loss": round(float(s1_out.training_loss), 4),
        "stage2_lr": float(config["stage2_lr"]),
        "stage2_epochs": int(s2_args.num_train_epochs),
        "stage2_warmup_steps": int(s2_args.warmup_steps),
        "early_stopping_patience": int(config.get("early_stopping_patience", 0)),
        "label_smoothing_factor": float(config["label_smoothing_factor"]),
        "precision": "bf16" if s2_args.bf16 else "fp32",
        "stage2_trainable_params": s2_trainable,
        "stage2_train_loss": round(float(s2_out.training_loss), 4),
        "stage1_log_history": trainer_s1.state.log_history,
        "stage2_log_history": trainer_s2.state.log_history,
        "split_counts": split_counts or {k: len(tokenized_ds[k]) for k in ["train", "validation", "test"]},
        "token_length_stats": token_stats or {},
    }
    (final_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[Training Complete] Saved model, tokenizer, training_args.json & run_metadata.json to {final_dir}")
    return s1_out, s2_out, metadata


def run_training_pipeline(config: dict[str, Any] = CONFIG) -> dict[str, Any]:
    """Execute full end-to-end training pipeline and return exported metadata."""
    set_deterministic_seed(int(config.get("seed", 42)))
    print(
        f"Device: {'cuda (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'cpu'} "
        f"| Smoke test: {config['smoke_test']}"
    )
    ds = load_unified_dataset(config, check_leakage=not config.get("smoke_test"))
    split_counts = {k: len(ds[k]) for k in ["train", "validation", "test"]}
    for split_name in ["train", "validation", "test"]:
        dirs = collections.Counter(ds[split_name]["direction"])
        tiers = collections.Counter(ds[split_name]["tier"])
        print(f"  [{split_name}] rows={len(ds[split_name]):,} | directions={dict(dirs)} | tiers={dict(tiers)}")

    active_pieces = collect_active_lojban_tokens(config, ds["train"])
    tokenizer, model, added_toks = build_extended_tokenizer_and_model(
        config["model_name"], active_pieces, Path(config["tokenizer_dir"])
    )
    print(
        f"Injected {added_toks:,} pruned Lojban pieces (from {len(active_pieces):,} >= {config['vocab_min_freq']} freq). "
        f"New vocab size: {len(tokenizer):,}"
    )

    for label, sample_txt in [
        ("LOJBAN", ".i mi tadni la .lojban. ki'u lo nu mi pu finti lo xamgu sampla"),
        ("ENGLISH", "Hello, I am smiling at the small computer."),
    ]:
        dec = tokenizer.decode(tokenizer.encode(sample_txt), skip_special_tokens=True)
        assert dec == sample_txt, f"Round-trip mismatch on {label}: {dec!r} != {sample_txt!r}"
    print("Tokenizer round-trip verified (Lojban + English exact match).")

    token_stats = compute_token_length_stats(ds, tokenizer, max_length=int(config["max_length"]))

    preprocess_fn = make_preprocess_fn(tokenizer, max_length=int(config["max_length"]))
    tokenized_ds = ds.map(
        preprocess_fn,
        batched=True,
        remove_columns=ds["train"].column_names,
    )
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    compute_metrics_fn = make_compute_metrics(tokenizer)

    _, _, metadata = run_two_stage_training(
        model=model,
        tokenizer=tokenizer,
        tokenized_ds=tokenized_ds,
        data_collator=data_collator,
        compute_metrics_fn=compute_metrics_fn,
        config=config,
        token_stats=token_stats,
        split_counts=split_counts,
    )
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Flan-T5-small v2 on bidirectional English-Lojban dataset.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast deterministic local CPU smoke test.")
    parser.add_argument("--smoke-train-rows", type=int, default=64, help="Train rows for smoke test.")
    parser.add_argument("--smoke-eval-rows", type=int, default=32, help="Val/test rows for smoke test.")
    parser.add_argument("--data-source", choices=["hf", "local_parquet"], default=None)
    parser.add_argument("--local-parquet-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--stage2-lr", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.smoke_test:
        os.environ["T5_SMOKE_TEST"] = "1"
    cfg = build_default_config()
    if args.smoke_test:
        cfg["smoke_test"] = True
        cfg["smoke_train_rows"] = args.smoke_train_rows
        cfg["smoke_eval_rows"] = args.smoke_eval_rows
        cfg["batch_size"] = args.batch_size or 4
        cfg["gradient_accumulation_steps"] = 1
        cfg["tokenizer_dir"] = Path(cfg["base_dir"]) / "tmp_smoke_tokenizer"
        cfg["stage1_dir"] = Path(cfg["base_dir"]) / "tmp_smoke_stage1"
        cfg["stage2_dir"] = Path(cfg["base_dir"]) / "tmp_smoke_stage2"
    if args.data_source:
        cfg["data_source"] = args.data_source
    if args.local_parquet_dir:
        cfg["local_parquet_dir"] = args.local_parquet_dir
    if args.output_dir:
        cfg["final_dir"] = args.output_dir
    if args.batch_size and not args.smoke_test:
        cfg["batch_size"] = args.batch_size
    if args.grad_accum_steps is not None:
        cfg["gradient_accumulation_steps"] = args.grad_accum_steps
    if args.stage2_epochs is not None:
        cfg["stage2_epochs"] = args.stage2_epochs
    if args.stage2_lr is not None:
        cfg["stage2_lr"] = args.stage2_lr
    if args.max_length is not None:
        cfg["max_length"] = args.max_length
    if args.seed is not None:
        cfg["seed"] = args.seed
    return run_training_pipeline(cfg)


if __name__ == "__main__":
    main()
