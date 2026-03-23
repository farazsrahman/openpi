"""
Verifies that MultiHeadAttention is numerically equivalent to
nn.MultiHeadDotProductAttention, both in isolation and as part of the full
SigLIP encoder.

Run with:
    uv run python -m pytest tests/test_siglip_attention.py -v
or:
    uv run python tests/test_siglip_attention.py
"""

import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import pytest

from openpi.models.siglip import MultiHeadAttention, Encoder1DBlock, Encoder


# ── Helpers ───────────────────────────────────────────────────────────────────

def assert_allclose(a, b, *, atol, label=""):
    a, b = np.asarray(a), np.asarray(b)
    max_err = np.abs(a - b).max()
    assert float(max_err) <= atol, f"{label} max abs error {float(max_err):.2e} exceeds atol {atol:.2e}"


# ── Test 1: Module unit test ──────────────────────────────────────────────────

@pytest.mark.parametrize("dtype_mm", ["float32", "bfloat16"])
def test_module_equivalence(dtype_mm):
    """MultiHeadAttention must produce the same x_out as nn.MultiHeadDotProductAttention
    when given identical weights, and its attention weights must be a valid probability
    distribution (rows sum to 1)."""
    B, L, D, H = 2, 32, 64, 4
    x = jax.random.normal(jax.random.key(0), (B, L, D)).astype(dtype_mm)

    # --- initialise our module and harvest its params ---
    new_module = MultiHeadAttention(
        num_heads=H,
        dtype_mm=dtype_mm,
        name="MultiHeadDotProductAttention_0",
    )
    params = new_module.init(jax.random.key(1), x)

    # --- reference: nn.MultiHeadDotProductAttention with the SAME params ---
    # Parameter names ("query", "key", "value", "out") match, so we can pass
    # params directly.
    ref_module = nn.MultiHeadDotProductAttention(
        num_heads=H,
        kernel_init=nn.initializers.xavier_uniform(),
        dtype=dtype_mm,
    )

    x_out_new, attn = new_module.apply(params, x)
    x_out_ref = ref_module.apply(params, x, x)  # self-attention: query=x, kv=x

    # Tolerance is loose for bfloat16 due to reduced precision.
    atol = 1e-5 if dtype_mm == "float32" else 1e-2
    assert_allclose(x_out_new, x_out_ref, atol=atol,
                    label=f"x_out [{dtype_mm}]")

    # Attention weights must be a valid probability distribution over keys.
    # Softmax is computed in float32 then cast to dtype_mm, so row sums when
    # re-accumulated in float32 won't be bit-exact for bfloat16.
    attn_f32 = np.asarray(attn).astype(np.float32)
    row_sums = attn_f32.sum(axis=-1)  # (B, H, L)
    row_sum_atol = 1e-5 if dtype_mm == "float32" else 5e-3
    assert_allclose(row_sums, np.ones_like(row_sums), atol=row_sum_atol,
                    label=f"attn row sums [{dtype_mm}]")

    print(f"  [PASS] test_module_equivalence dtype={dtype_mm}  max_err={float(np.abs(np.asarray(x_out_new, dtype=np.float32) - np.asarray(x_out_ref, dtype=np.float32)).max()):.2e}")


# ── Test 2: Full SigLIP encoder ───────────────────────────────────────────────

@pytest.mark.parametrize("dtype_mm", ["float32", "bfloat16"])
@pytest.mark.parametrize("use_scan", [False, True])
def test_encoder_equivalence(dtype_mm, use_scan):
    """The full Encoder (new MultiHeadAttention) must produce the same final
    hidden states as a reference Encoder built with nn.MultiHeadDotProductAttention,
    given identical weights.  Also checks that attn_weights has the right shape."""
    depth, num_heads, width, mlp_dim = 3, 4, 32, 64
    B, L = 2, 16
    x = jax.random.normal(jax.random.key(0), (B, L, width)).astype(dtype_mm)

    # Build a reference Encoder1DBlock using the old nn.MultiHeadDotProductAttention.
    class RefEncoder1DBlock(nn.Module):
        mlp_dim: int | None = None
        num_heads: int = 12
        dropout: float = 0.0
        dtype_mm: str = "float32"

        @nn.compact
        def __call__(self, x, deterministic=True):
            out = {}
            y = nn.LayerNorm(dtype=self.dtype_mm)(x)
            y = out["sa"] = nn.MultiHeadDotProductAttention(
                num_heads=self.num_heads,
                kernel_init=nn.initializers.xavier_uniform(),
                deterministic=deterministic,
                dtype=self.dtype_mm,
            )(y, y)
            x = out["+sa"] = x + y
            y = nn.LayerNorm(dtype=self.dtype_mm)(x)
            from openpi.models.siglip import MlpBlock
            y = out["mlp"] = MlpBlock(mlp_dim=self.mlp_dim, dtype_mm=self.dtype_mm)(y, deterministic)
            x = out["+mlp"] = x + y
            return x, out

    class RefEncoder(nn.Module):
        depth: int
        mlp_dim: int | None = None
        num_heads: int = 12
        dropout: float = 0.0
        scan: bool = False
        remat_policy: str = "nothing_saveable"
        dtype_mm: str = "float32"

        @nn.compact
        def __call__(self, x, deterministic=True):
            out = {}
            if self.scan:
                block = nn.remat(RefEncoder1DBlock, prevent_cse=False, static_argnums=(2,),
                                 policy=getattr(jax.checkpoint_policies, self.remat_policy, None))
                x, scan_out = nn.scan(
                    block,
                    variable_axes={"params": 0},
                    split_rngs={"params": True, "dropout": True},
                    in_axes=nn.broadcast,
                    length=self.depth,
                )(name="encoderblock", dtype_mm=self.dtype_mm, mlp_dim=self.mlp_dim,
                  num_heads=self.num_heads, dropout=self.dropout)(x, deterministic)
                for lyr in range(self.depth):
                    out[f"block{lyr:02d}"] = jax.tree.map(lambda o, lyr=lyr: o[lyr], scan_out)
            else:
                for lyr in range(self.depth):
                    x, out[f"block{lyr:02d}"] = RefEncoder1DBlock(
                        name=f"encoderblock_{lyr}", dtype_mm=self.dtype_mm,
                        mlp_dim=self.mlp_dim, num_heads=self.num_heads, dropout=self.dropout,
                    )(x, deterministic)
            return nn.LayerNorm(name="encoder_norm", dtype=self.dtype_mm)(x), out

    # --- init new Encoder and harvest params ---
    new_enc = Encoder(depth=depth, num_heads=num_heads, mlp_dim=mlp_dim,
                      dtype_mm=dtype_mm, scan=use_scan)
    params = new_enc.init(jax.random.key(2), x)

    # --- run new encoder (returns attn_weights) ---
    (x_out_new, enc_out_new) = new_enc.apply(params, x)

    # --- run reference encoder with SAME params ---
    ref_enc = RefEncoder(depth=depth, num_heads=num_heads, mlp_dim=mlp_dim,
                         dtype_mm=dtype_mm, scan=use_scan)
    (x_out_ref, _) = ref_enc.apply(params, x)

    # bfloat16: each stacked layer adds ~1 ULP of rounding error, so the multi-layer
    # encoder needs a looser tolerance than the single-module test.
    atol = 1e-5 if dtype_mm == "float32" else 5e-2
    assert_allclose(x_out_new, x_out_ref, atol=atol,
                    label=f"encoder x_out [dtype={dtype_mm} scan={use_scan}]")

    # Check attn_weights shape is correct only in scan mode (non-scan exposes per-block).
    if use_scan:
        attn = enc_out_new["attn_weights"]
        assert attn.shape == (depth, B, num_heads, L, L), \
            f"unexpected attn_weights shape: {attn.shape}"

    print(f"  [PASS] test_encoder_equivalence dtype={dtype_mm} scan={use_scan}  "
          f"max_err={float(np.abs(np.asarray(x_out_new, dtype=np.float32) - np.asarray(x_out_ref, dtype=np.float32)).max()):.2e}")


# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Test 1: MultiHeadAttention module equivalence")
    for dtype in ["float32", "bfloat16"]:
        test_module_equivalence(dtype)

    print("\nTest 2: Full Encoder equivalence")
    for dtype in ["float32", "bfloat16"]:
        for scan in [False, True]:
            test_encoder_equivalence(dtype, scan)

    print("\nAll tests passed.")
