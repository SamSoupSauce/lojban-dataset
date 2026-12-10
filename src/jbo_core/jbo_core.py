"""JAX (flax.nnx) 5-stage Encoder->CNN->Attention->CNN->Decoder core model for Lojban."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx


@dataclass(frozen=True)
class JboCoreConfig:
    """Static architecture configuration sized for Coral Edge TPU on-chip SRAM."""

    vocab_size: int = 2048      # 1,342 gismu + core cmavo + morpho-subwords
    d_model: int = 256          # Systolic-aligned hidden dim
    n_heads: int = 4            # d_head = 64
    d_ff: int = 512             # 2x expansion to fit Coral SRAM budget
    conv_kernel: int = 5        # Local predicate-phrase receptive field
    enc_len: int = 96           # Static Lojban world-state / premise length
    dec_len: int = 32           # Static Lojban deduction / action length
    dropout_rate: float = 0.0   # 0.0 for deterministic inference / TFLite export


class DepthwiseSeparableConv1D(nnx.Module):
    """TFLite/Coral-friendly 1D conv (lowers cleanly to DEPTHWISE_CONV_2D + CONV_2D)."""

    def __init__(self, d_model: int, kernel_size: int, causal: bool, *, rngs: nnx.Rngs):
        self.causal = causal
        self.kernel_size = kernel_size
        self.dw_conv = nnx.Conv(
            in_features=d_model,
            out_features=d_model,
            kernel_size=(kernel_size,),
            feature_group_count=d_model,
            padding="VALID",
            rngs=rngs,
        )
        self.pw_conv = nnx.Linear(d_model, d_model, rngs=rngs)
        self.norm = nnx.LayerNorm(d_model, epsilon=1e-5, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        residual = x
        h = self.norm(x)
        if self.causal:
            h = jnp.pad(h, ((0, 0), (self.kernel_size - 1, 0), (0, 0)))
        else:
            pad_left = (self.kernel_size - 1) // 2
            pad_right = self.kernel_size - 1 - pad_left
            h = jnp.pad(h, ((0, 0), (pad_left, pad_right), (0, 0)))
        h = jax.nn.relu6(self.dw_conv(h))
        h = self.pw_conv(h)
        return residual + h


class FeedForward(nnx.Module):
    """ReLU6 FFN for integer Edge TPU execution."""

    def __init__(self, d_model: int, d_ff: int, *, rngs: nnx.Rngs):
        self.norm = nnx.LayerNorm(d_model, epsilon=1e-5, rngs=rngs)
        self.w1 = nnx.Linear(d_model, d_ff, rngs=rngs)
        self.w2 = nnx.Linear(d_ff, d_model, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        h = self.norm(x)
        h = self.w2(jax.nn.relu6(self.w1(h)))
        return x + h


class AttentionBlock(nnx.Module):
    """Multi-head self-attention + ReLU6 FFN (bidirectional for enc, causal for dec)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, rngs: nnx.Rngs):
        self.norm = nnx.LayerNorm(d_model, epsilon=1e-5, rngs=rngs)
        self.mha = nnx.MultiHeadAttention(
            num_heads=n_heads,
            in_features=d_model,
            decode=False,
            rngs=rngs,
        )
        self.ffn = FeedForward(d_model, d_ff, rngs=rngs)

    def __call__(self, x: jax.Array, mask: jax.Array | None = None) -> jax.Array:
        h = self.norm(x)
        h = self.mha(h, mask=mask)
        x = x + h
        return self.ffn(x)


class JboNativeLogicCore(nnx.Module):
    """
    5-Stage Coral-friendly architecture:
      1. Encoder: Token + Learned Pos Embedding
      2. Pre-CNN: Bidirectional Depthwise-Separable Conv1D (local cmavo/gismu grouping)
      3. Attention: Bidirectional Self-Attention (global x1..x5 & logical connective binding)
      4. Post-CNN: Bidirectional Depthwise-Separable Conv1D (state compression)
      5. Decoder: Prefix-Concatenated Causal Attention (autoregressive Lojban generation)
    """

    def __init__(self, cfg: JboCoreConfig, *, rngs: nnx.Rngs):
        self.cfg = cfg
        total_len = cfg.enc_len + cfg.dec_len

        # 1. Input Encoder (tied with output LM head)
        self.token_embed = nnx.Embed(cfg.vocab_size, cfg.d_model, rngs=rngs)
        self.pos_embed = nnx.Param(
            jax.random.normal(rngs.params(), (1, total_len, cfg.d_model)) * 0.02
        )
        self.enc_norm = nnx.LayerNorm(cfg.d_model, epsilon=1e-5, rngs=rngs)

        # 2. Pre-Attention CNN (2 blocks)
        self.pre_cnn = nnx.List([
            DepthwiseSeparableConv1D(cfg.d_model, cfg.conv_kernel, causal=False, rngs=rngs),
            FeedForward(cfg.d_model, cfg.d_ff, rngs=rngs),
        ])

        # 3. Middle Bidirectional Attention (2 blocks)
        self.mid_attn = nnx.List([
            AttentionBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, rngs=rngs),
            AttentionBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, rngs=rngs),
        ])

        # 4. Post-Attention CNN (2 blocks)
        self.post_cnn = nnx.List([
            DepthwiseSeparableConv1D(cfg.d_model, cfg.conv_kernel, causal=False, rngs=rngs),
            FeedForward(cfg.d_model, cfg.d_ff, rngs=rngs),
        ])

        # 5. Causal Decoder (2 blocks operating over [encoded_prefix ; dec_tokens])
        self.dec_blocks = nnx.List([
            AttentionBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, rngs=rngs),
            AttentionBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, rngs=rngs),
        ])
        self.final_norm = nnx.LayerNorm(cfg.d_model, epsilon=1e-5, rngs=rngs)

    def build_prefix_causal_mask(self) -> jax.Array:
        """
        Prefix tokens [0 : enc_len] attend bidirectionally to all prefix tokens.
        Decoder tokens [enc_len : enc_len + dec_len] attend to all prefix tokens
        plus causal decoder tokens up to current position.
        """
        enc_len, dec_len = self.cfg.enc_len, self.cfg.dec_len
        total_len = enc_len + dec_len
        idx = jnp.arange(total_len)
        q_idx = idx[:, None]
        k_idx = idx[None, :]

        is_prefix_q_and_k = jnp.logical_and(q_idx < enc_len, k_idx < enc_len)
        is_dec_q_and_valid_k = jnp.logical_and(q_idx >= enc_len, k_idx <= q_idx)
        mask = jnp.logical_or(is_prefix_q_and_k, is_dec_q_and_valid_k)
        return mask[None, None, :, :]  # (1, 1, T, T)

    def __call__(self, enc_ids: jax.Array, dec_ids: jax.Array) -> jax.Array:
        """
        Args:
          enc_ids: (B, enc_len) int32 — Lojban world-state / premise tokens
          dec_ids: (B, dec_len) int32 — Shifted Lojban target / action tokens
        Returns:
          logits: (B, dec_len, vocab_size) float32
        """
        enc_len, dec_len = self.cfg.enc_len, self.cfg.dec_len

        # 1. Encoder embeddings
        enc_x = self.token_embed(enc_ids) + self.pos_embed[...][:, :enc_len, :]
        enc_x = self.enc_norm(enc_x)

        # 2. Pre-Attention CNN
        for layer in self.pre_cnn:
            enc_x = layer(enc_x)

        # 3. Middle Bidirectional Attention
        for block in self.mid_attn:
            enc_x = block(enc_x, mask=None)

        # 4. Post-Attention CNN
        for block in self.post_cnn:
            enc_x = block(enc_x)

        # 5. Decoder over concatenated [enc_memory ; dec_embeddings]
        dec_x = self.token_embed(dec_ids) + self.pos_embed[...][:, enc_len : enc_len + dec_len, :]
        joint = jnp.concatenate([enc_x, dec_x], axis=1)

        prefix_causal_mask = self.build_prefix_causal_mask()
        for block in self.dec_blocks:
            joint = block(joint, mask=prefix_causal_mask)

        dec_out = self.final_norm(joint[:, enc_len:, :])
        logits = dec_out @ self.token_embed.embedding[...].T
        return logits


def count_parameters(model: JboNativeLogicCore) -> int:
    """Return total trainable parameter count across all JAX leaves."""
    params = nnx.state(model, nnx.Param)
    return int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params)))


if __name__ == "__main__":
    cfg = JboCoreConfig()
    model = JboNativeLogicCore(cfg, rngs=nnx.Rngs(0))
    total_params = count_parameters(model)

    dummy_enc = jnp.zeros((2, cfg.enc_len), dtype=jnp.int32)
    dummy_dec = jnp.zeros((2, cfg.dec_len), dtype=jnp.int32)
    out = model(dummy_enc, dummy_dec)

    print(f"Total parameters: {total_params:,} (~{total_params / 1e6:.2f} MB in INT8)")
    print(f"Output logits shape: {out.shape}")
