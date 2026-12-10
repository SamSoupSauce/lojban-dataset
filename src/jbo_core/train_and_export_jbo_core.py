#!/usr/bin/env python3
"""
Train JboNativeLogicCore in JAX (flax.nnx + Optax), validate generated Lojban
via camxes.js, save checkpoint artifacts, and optionally export full-integer
INT8 TFLite for Google Coral Edge TPU.

Expected JSONL format (train.jsonl / val.jsonl):
  {"premise": "lo spati cu pelxu .i lo djacu cu sutra", "conclusion": "ko djacu lumci lo spati"}
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import sentencepiece as spm
from flax import nnx

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval_flan_t5_lojban import validate_lojban_batch  # noqa: E402
from src.jbo_core.jbo_core import JboCoreConfig, JboNativeLogicCore, count_parameters  # noqa: E402
from train_flan_t5_lojban import build_default_config  # noqa: E402

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


def load_pairs(jsonl_path: Path) -> list[tuple[str, str]]:
    """Load (premise, conclusion) pairs from a JSONL file."""
    pairs: list[tuple[str, str]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pairs.append((row["premise"].strip(), row["conclusion"].strip()))
    return pairs


def encode_dataset(
    pairs: list[tuple[str, str]],
    sp: spm.SentencePieceProcessor,
    enc_len: int,
    dec_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Encode (premise, conclusion) pairs into static-shape int32 arrays:
      enc_ids:     (N, enc_len)
      dec_in_ids:  (N, dec_len) [<bos>, t_0, ..., t_{D-2}]
      dec_tgt_ids: (N, dec_len) [t_0, ..., t_{D-2}, <eos>]
    """
    n = len(pairs)
    enc_arr = np.full((n, enc_len), PAD_ID, dtype=np.int32)
    dec_in_arr = np.full((n, dec_len), PAD_ID, dtype=np.int32)
    dec_tgt_arr = np.full((n, dec_len), PAD_ID, dtype=np.int32)

    for i, (premise, conclusion) in enumerate(pairs):
        p_ids = sp.encode_as_ids(premise)[:enc_len]
        enc_arr[i, : len(p_ids)] = p_ids

        c_ids = sp.encode_as_ids(conclusion)[: dec_len - 1]
        seq = [BOS_ID] + c_ids + [EOS_ID]
        in_seq = seq[:-1][:dec_len]
        tgt_seq = seq[1:][:dec_len]

        dec_in_arr[i, : len(in_seq)] = in_seq
        dec_tgt_arr[i, : len(tgt_seq)] = tgt_seq

    return enc_arr, dec_in_arr, dec_tgt_arr


def compute_loss(
    model: JboNativeLogicCore,
    enc_ids: jax.Array,
    dec_in_ids: jax.Array,
    dec_tgt_ids: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute masked label-smoothed cross-entropy loss and token accuracy."""
    logits = model(enc_ids, dec_in_ids)
    mask = (dec_tgt_ids != PAD_ID).astype(jnp.float32)

    vocab_size = logits.shape[-1]
    one_hot = jax.nn.one_hot(dec_tgt_ids, vocab_size)
    smooth_targets = one_hot * 0.95 + (0.05 / vocab_size)

    log_probs = jax.nn.log_softmax(logits, axis=-1)
    token_loss = -jnp.sum(smooth_targets * log_probs, axis=-1)
    loss = jnp.sum(token_loss * mask) / jnp.maximum(jnp.sum(mask), 1.0)

    preds = jnp.argmax(logits, axis=-1)
    correct = ((preds == dec_tgt_ids).astype(jnp.float32)) * mask
    acc = jnp.sum(correct) / jnp.maximum(jnp.sum(mask), 1.0)
    return loss, acc


@nnx.jit
def train_step(
    model: JboNativeLogicCore,
    optimizer: nnx.Optimizer,
    enc_ids: jax.Array,
    dec_in_ids: jax.Array,
    dec_tgt_ids: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Run one JIT-compiled forward, backward, and Optax optimizer step."""
    grad_fn = nnx.value_and_grad(compute_loss, has_aux=True)
    (loss, acc), grads = grad_fn(model, enc_ids, dec_in_ids, dec_tgt_ids)
    optimizer.update(model, grads)
    return loss, acc


@nnx.jit
def greedy_step(
    model: JboNativeLogicCore,
    enc_ids: jax.Array,
    dec_in_ids: jax.Array,
    step_idx: jax.Array,
) -> jax.Array:
    """Predict next decoder token at step_idx with static tensor shapes."""
    logits = model(enc_ids, dec_in_ids)
    step_logits = logits[:, step_idx, :]
    return jnp.argmax(step_logits, axis=-1).astype(jnp.int32)


def generate_lojban(
    model: JboNativeLogicCore,
    sp: spm.SentencePieceProcessor,
    enc_ids: np.ndarray,
    dec_len: int,
) -> list[str]:
    """Static-shape greedy decoding matching Coral Edge TPU execution."""
    bsz = enc_ids.shape[0]
    if bsz == 0:
        return []
    dec_buf = np.full((bsz, dec_len), PAD_ID, dtype=np.int32)
    dec_buf[:, 0] = BOS_ID

    enc_jax = jnp.asarray(enc_ids)
    for t in range(dec_len - 1):
        next_tok = np.asarray(greedy_step(model, enc_jax, jnp.asarray(dec_buf), jnp.int32(t)))
        dec_buf[:, t + 1] = next_tok

    outputs: list[str] = []
    for row in dec_buf:
        toks: list[int] = []
        for tid in row[1:]:
            if tid in (EOS_ID, PAD_ID):
                break
            toks.append(int(tid))
        outputs.append(sp.decode_ids(toks).strip())
    return outputs


def validate_with_camxes(
    sentences: list[str], config: dict[str, Any] | None = None
) -> tuple[float | None, list[bool]]:
    """Validate generated Lojban predictions using ilmentufa/camxes.js."""
    if not sentences:
        return 0.0, []
    cfg = config or build_default_config()
    if not cfg.get("node_bin") or not cfg.get("ilmentufa_dir"):
        return None, []
    flags = validate_lojban_batch(sentences, config=cfg)
    rate = sum(1 for ok in flags if ok) / len(sentences)
    return rate, flags


def save_checkpoint_npz(model: JboNativeLogicCore, out_path: Path) -> Path:
    """Save JAX parameter leaves to compressed .npz for portable reload."""
    params = nnx.state(model, nnx.Param)
    flat = {
        "/".join(str(k) for k in path): np.asarray(val)
        for path, val in jax.tree_util.tree_leaves_with_path(params)
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **flat)
    return out_path


def export_coral_int8_tflite(
    model: JboNativeLogicCore,
    cfg: JboCoreConfig,
    cal_enc: np.ndarray,
    cal_dec: np.ndarray,
    out_tflite: Path,
) -> None:
    """
    Export JboNativeLogicCore to full-integer INT8 TFLite for edgetpu_compiler.
    Requires: tensorflow (with tf.lite.TFLiteConverter) + jax2tf.
    """
    try:
        import tensorflow as tf  # type: ignore
        from jax.experimental import jax2tf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "TFLite INT8 export requires TensorFlow (tf.lite.TFLiteConverter) + jax2tf, "
            "which is not installed in this Python 3.15 environment. Run with --export-tflite "
            "on Linux/Colab with TensorFlow installed."
        ) from exc

    graphdef, state = nnx.split(model)

    def forward_fn(enc_ids: jax.Array, dec_ids: jax.Array) -> jax.Array:
        m = nnx.merge(graphdef, state)
        return m(enc_ids, dec_ids)

    tf_fn = tf.function(
        jax2tf.convert(forward_fn, with_gradient=False, enable_xla=False),
        autograph=False,
        input_signature=[
            tf.TensorSpec(shape=(1, cfg.enc_len), dtype=tf.int32, name="enc_ids"),
            tf.TensorSpec(shape=(1, cfg.dec_len), dtype=tf.int32, name="dec_ids"),
        ],
    )
    concrete_func = tf_fn.get_concrete_function()

    def representative_dataset():
        n_cal = min(len(cal_enc), 200)
        for i in range(n_cal):
            yield [cal_enc[i : i + 1], cal_dec[i : i + 1]]

    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int32
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    out_tflite.parent.mkdir(parents=True, exist_ok=True)
    out_tflite.write_bytes(tflite_model)
    print(f"Exported INT8 TFLite -> {out_tflite} ({len(tflite_model) / 1e6:.2f} MB)")


def train_and_evaluate(
    tokenizer_path: Path = Path("artifacts/jbo_tokenizer/jbo_2048.model"),
    train_jsonl: Path = Path("data/lojban_logic/train.jsonl"),
    val_jsonl: Path = Path("data/lojban_logic/val.jsonl"),
    out_dir: Path = Path("artifacts/jbo_core_v1"),
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 6e-4,
    smoke_test: bool = False,
    export_tflite: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train JboNativeLogicCore with Optax, run camxes.js eval, and save artifacts."""
    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    cfg = JboCoreConfig(vocab_size=sp.get_piece_size())

    train_pairs = load_pairs(train_jsonl)
    val_pairs = load_pairs(val_jsonl)
    if smoke_test:
        train_pairs = train_pairs[:128]
        val_pairs = val_pairs[:32]
        epochs = min(epochs, 2)
        batch_size = min(batch_size, 16)

    tr_enc, tr_dec_in, tr_dec_tgt = encode_dataset(train_pairs, sp, cfg.enc_len, cfg.dec_len)
    va_enc, va_dec_in, va_dec_tgt = encode_dataset(val_pairs, sp, cfg.enc_len, cfg.dec_len)

    steps_per_epoch = max(len(tr_enc) // batch_size, 1)
    total_steps = max(steps_per_epoch * epochs, 1)

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-6,
        peak_value=lr,
        warmup_steps=max(int(total_steps * 0.05), 1),
        decay_steps=total_steps,
        end_value=1e-5,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=schedule, weight_decay=0.01),
    )

    model = JboNativeLogicCore(cfg, rngs=nnx.Rngs(seed))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    total_params = count_parameters(model)

    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(tr_enc))
        losses: list[float] = []
        accs: list[float] = []

        for start in range(0, max(1, len(tr_enc) - batch_size + 1), batch_size):
            idx = perm[start : start + batch_size]
            if len(idx) == 0:
                continue
            loss, acc = train_step(
                model,
                optimizer,
                jnp.asarray(tr_enc[idx]),
                jnp.asarray(tr_dec_in[idx]),
                jnp.asarray(tr_dec_tgt[idx]),
            )
            losses.append(float(loss))
            accs.append(float(acc))

        val_eval_n = min(len(va_enc), 256)
        val_loss, val_acc = compute_loss(
            model,
            jnp.asarray(va_enc[:val_eval_n]),
            jnp.asarray(va_dec_in[:val_eval_n]),
            jnp.asarray(va_dec_tgt[:val_eval_n]),
        )
        ep_metrics = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(losses)), 4),
            "train_acc": round(float(np.mean(accs)), 4),
            "val_loss": round(float(val_loss), 4),
            "val_acc": round(float(val_acc), 4),
        }
        history.append(ep_metrics)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={ep_metrics['train_loss']:.4f} train_acc={ep_metrics['train_acc']:.4f} | "
            f"val_loss={ep_metrics['val_loss']:.4f} val_acc={ep_metrics['val_acc']:.4f}"
        )

    eval_n = min(len(va_enc), 32 if smoke_test else 64)
    sample_preds = generate_lojban(model, sp, va_enc[:eval_n], cfg.dec_len)
    camxes_rate, camxes_flags = validate_with_camxes(sample_preds)

    ckpt_path = save_checkpoint_npz(model, out_dir / "model_params.npz")
    summary = {
        "smoke_test": smoke_test,
        "total_params": total_params,
        "estimated_int8_mb": round(total_params / 1e6, 2),
        "train_rows": len(tr_enc),
        "val_rows": len(va_enc),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "history": history,
        "eval_sample_n": eval_n,
        "camxes_valid_count": sum(1 for f in camxes_flags if f) if camxes_flags else 0,
        "camxes_pass_rate": round(camxes_rate * 100.0, 2) if camxes_rate is not None else None,
        "sample_outputs": [
            {"premise": p, "target": t, "prediction": pred}
            for (p, t), pred in zip(val_pairs[:5], sample_preds[:5])
        ],
        "checkpoint_path": str(ckpt_path),
    }
    (out_dir / "train_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if export_tflite:
        export_coral_int8_tflite(
            model=model,
            cfg=cfg,
            cal_enc=va_enc,
            cal_dec=va_dec_in,
            out_tflite=out_dir / "jbo_core_int8.tflite",
        )

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate JboNativeLogicCore in JAX.")
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/jbo_tokenizer/jbo_2048.model"))
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/lojban_logic/train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/lojban_logic/val.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/jbo_core_v1"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--export-tflite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    return train_and_evaluate(
        tokenizer_path=args.tokenizer,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        smoke_test=args.smoke_test,
        export_tflite=args.export_tflite,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
