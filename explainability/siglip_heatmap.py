"""
Plots SigLIP attention heatmaps overlaid on trajectory frames.

For each sampled inference step, a separate SigLIP forward pass captures all
per-layer, per-head attention weights. These are aggregated to a (16, 16)
patch-grid heatmap (one solid block per patch) and blended over the original frame.

Attended-to map (column mean): for each patch j, the mean attention weight received
from all query patches — attn.mean(layers).mean(heads).mean(queries).

Rollout (--layer-aggregation rollout): attention rollout across layers
(Abnar & Zuidema 2020), which accounts for residual connections.

Camera, layer, head, and aggregation method are all controllable via CLI flags.

Usage:
    uv run python attention_heatmap.py --ckpt-path checkpoints/openpi-assets/checkpoints/pi05_droid
    uv run python attention_heatmap.py --ckpt-path ... --layer-idx 5 --head-idx 0 --layer-aggregation rollout
"""

import pathlib
import logging

import numpy as np
import jax.numpy as jnp
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────────────
TASK_PROMPT = "pick up the pineapple"
ACTION_HORIZON = 15

# Which camera to visualize. Options: "exterior" | "wrist"
CAMERA = "exterior"

_CAMERA_DIR = {
    "exterior": "varied_camera_1",
    "wrist": "hand_camera",
}

PATCH_GRID = 16    # SigLIP So400m/14: 224 / 14 = 16 patches per side
N_GRID_FRAMES = 12  # max frames shown in the output grid
HEATMAP_ALPHA = 0.55  # blend weight of colormap over original image

_REPO_ROOT = pathlib.Path(__file__).parent.parent
DEFAULT_TRAJ_DIR = _REPO_ROOT / "recorded_trajectories/data/example/aawr_pineapple"
_OUT_DIR = pathlib.Path(__file__).parent / "out"
# ─────────────────────────────────────────────────────────────────────────────


def _find_frames_dir(traj_dir: pathlib.Path, camera_dir: str) -> pathlib.Path:
    candidates = [
        traj_dir / "recordings" / "frames" / camera_dir,
        traj_dir / "frames" / camera_dir,
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"Cannot find frames for '{camera_dir}' in {traj_dir}. Tried: {candidates}"
    )


def load_frames(traj_dir: pathlib.Path) -> list[np.ndarray]:
    """Load sorted JPEG frames for the configured camera as uint8 (H, W, 3) arrays."""
    frames_dir = _find_frames_dir(traj_dir, _CAMERA_DIR[CAMERA])
    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"No .jpg frames found in {frames_dir}")
    return [np.array(Image.open(p)) for p in frame_paths]


def _preprocess(img_uint8: np.ndarray) -> jnp.ndarray:
    """uint8 (H, W, 3) → float32 [-1, 1] batch (1, 224, 224, 3).

    Uses a plain PIL resize to 224×224 for clean display without black bars.
    Note: true inference preprocessing uses resize_with_pad (letterbox), so there
    is a minor aspect-ratio difference, acceptable for attention debugging.
    """
    if img_uint8.shape[:2] != (224, 224):
        img_uint8 = np.array(Image.fromarray(img_uint8).resize((224, 224), Image.BILINEAR))
    img = img_uint8.astype(np.float32) / 255.0 * 2.0 - 1.0
    return jnp.asarray(img[np.newaxis])  # (1, 224, 224, 3)


def _attention_rollout(attn_all_layers: np.ndarray) -> np.ndarray:
    """Attention rollout across layers (Abnar & Zuidema 2020).

    Args:
        attn_all_layers: float32 (num_layers, L, L) — one matrix per layer,
                         already aggregated over heads.

    Returns float32 (L, L) rollout matrix R where R[i, k] is the total
    attention weight from output token i back to input token k, accounting
    for residual connections at every layer.
    """
    num_layers, L, _ = attn_all_layers.shape
    R = np.eye(L, dtype=np.float32)
    for layer in range(num_layers):
        # Add identity for residual connection, then re-normalize rows.
        A_hat = 0.5 * attn_all_layers[layer] + 0.5 * np.eye(L)
        A_hat = A_hat / A_hat.sum(axis=-1, keepdims=True)
        R = A_hat @ R  # accumulate: R = A_hat_L @ ... @ A_hat_1
    return R  # (L, L)


def extract_attention(
    policy,
    img_uint8: np.ndarray,
    layer_idx: int | None = None,
    head_idx: int | None = None,
    layer_aggregation: str = "mean",
) -> np.ndarray:
    """Run SigLIP on a single 224×224 frame and return the aggregated attention map.

    Args:
        layer_idx:          Select a single layer (0-26). Ignored when layer_aggregation='rollout'.
        head_idx:           Select a single head (0-15). If None, average all heads.
        layer_aggregation:  'mean' — average (or select) layers then take column mean.
                            'rollout' — attention rollout across all layers (uses all layers,
                            ignores layer_idx).

    Returns float32 (PATCH_GRID, PATCH_GRID) normalized to [0, 1].
    """
    img_batch = _preprocess(img_uint8)  # (1, 224, 224, 3)
    _, out = policy._model.PaliGemma.img(img_batch, train=False)

    # attn_weights shape with scan=True: (num_layers, 1, num_heads, L_q, L_k)
    #   num_layers=27, num_heads=16, L=256 for So400m/14 on 224×224 input
    attn = np.asarray(out["encoder"]["attn_weights"], dtype=np.float32)
    attn = attn[:, 0, :, :, :]  # drop batch dim → (num_layers, num_heads, L, L)

    # Head aggregation (applied per layer before any layer aggregation).
    if head_idx is not None:
        attn = attn[:, head_idx, :, :]   # (num_layers, L, L)
    else:
        attn = attn.mean(axis=1)         # (num_layers, L, L)

    if layer_aggregation == "rollout":
        R = _attention_rollout(attn)     # (L, L)
        result = R.mean(axis=0)          # column mean → (L,)  attended-to map
    else:
        # mean (or single-layer) aggregation
        if layer_idx is not None:
            A = attn[layer_idx]          # (L, L)
        else:
            A = attn.mean(axis=0)        # (L, L)
        result = A.mean(axis=-2)         # column mean → (L,)

    result = result.reshape(PATCH_GRID, PATCH_GRID)
    result = (result - result.min()) / (result.max() - result.min() + 1e-8)
    return result  # float32 (16, 16) in [0, 1]


def overlay_heatmap(img_uint8: np.ndarray, attn_map: np.ndarray) -> np.ndarray:
    """Expand attn_map to 224×224 (solid patch blocks) and blend with frame.

    img_uint8 must be 224×224. Returns uint8 (224, 224, 3).
    """
    import matplotlib.cm as cm

    patch_px = 224 // PATCH_GRID  # 14px per patch
    upsampled = np.repeat(np.repeat(attn_map, patch_px, axis=0), patch_px, axis=1)  # (224, 224)
    colored = (cm.inferno(upsampled)[:, :, :3] * 255).astype(np.uint8)
    return (HEATMAP_ALPHA * colored + (1 - HEATMAP_ALPHA) * img_uint8).astype(np.uint8)


def save_grid(
    frames: list[np.ndarray],
    attn_maps: list[np.ndarray],
    steps: list[int],
    traj_dir: pathlib.Path,
    out_path: pathlib.Path,
    layer_idx: int | None,
    head_idx: int | None,
    layer_aggregation: str,
) -> None:
    """Save a 2-row grid: top row = original frames, bottom row = heatmap overlays."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(frames)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 7))
    if n == 1:
        axes = axes[:, np.newaxis]

    layer_str = "rollout" if layer_aggregation == "rollout" else (f"layer={layer_idx}" if layer_idx is not None else "mean(layers)")
    head_str = f"head={head_idx}" if head_idx is not None else "mean(heads)"
    fig.suptitle(
        f"SigLIP attention heatmaps — {traj_dir.name}\n"
        f"camera={CAMERA}  agg={layer_str}·{head_str}·mean(queries)",
        fontsize=10,
    )

    for col, (frame, attn, t) in enumerate(zip(frames, attn_maps, steps)):
        axes[0, col].imshow(frame)
        axes[0, col].axis("off")
        axes[0, col].set_title(f"t={t}", fontsize=8)

        axes[1, col].imshow(overlay_heatmap(frame, attn))
        axes[1, col].axis("off")

    axes[0, 0].set_ylabel("original", fontsize=9, rotation=0, labelpad=40)
    axes[1, 0].set_ylabel("attn overlay", fontsize=9, rotation=0, labelpad=40)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    logging.info(f"Grid saved to {out_path.resolve()}")


def main(ckpt_path: pathlib.Path, traj_dir: pathlib.Path, n_frames: int, layer_idx: int | None, head_idx: int | None, layer_aggregation: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from openpi.policies import policy_config
    from openpi.training import config as _config

    logging.info(f"Using checkpoint: {ckpt_path}  camera: {CAMERA}")
    config = _config.get_config("pi05_droid")
    policy = policy_config.create_trained_policy(config, ckpt_path)

    frames = load_frames(traj_dir)
    T = len(frames)
    logging.info(f"Loaded {T} frames")

    # Inference cadence: one SigLIP call per ACTION_HORIZON frames (same as rollout)
    all_steps = list(range(0, T, ACTION_HORIZON))

    # Sub-sample up to n_frames evenly for the grid
    if len(all_steps) <= n_frames:
        sampled = all_steps
    else:
        idx = np.linspace(0, len(all_steps) - 1, n_frames, dtype=int)
        sampled = [all_steps[i] for i in idx]

    logging.info(f"Extracting attention for {len(sampled)} steps: {sampled}")

    sampled_frames, attn_maps = [], []
    for t in sampled:
        frame = frames[t]
        # Resize to 224×224 for display so heatmap patches align exactly.
        if frame.shape[:2] != (224, 224):
            frame = np.array(Image.fromarray(frame).resize((224, 224), Image.BILINEAR))
        attn = extract_attention(policy, frame, layer_idx=layer_idx, head_idx=head_idx, layer_aggregation=layer_aggregation)
        sampled_frames.append(frame)
        attn_maps.append(attn)
        logging.info(f"t={t:03d} | attn range [{attn.min():.3f}, {attn.max():.3f}]")

    _OUT_DIR.mkdir(exist_ok=True)
    save_grid(sampled_frames, attn_maps, sampled, traj_dir, _OUT_DIR / "siglip_heatmap.png", layer_idx, head_idx, layer_aggregation)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SigLIP attention heatmap grid over a trajectory.")
    parser.add_argument("--ckpt-path", type=pathlib.Path, required=True)
    parser.add_argument("--traj-dir", type=pathlib.Path, default=DEFAULT_TRAJ_DIR)
    parser.add_argument(
        "--n-frames",
        type=int,
        default=N_GRID_FRAMES,
        help=f"Number of frames to show in the grid (default: {N_GRID_FRAMES}).",
    )
    parser.add_argument(
        "--layer-idx",
        type=int,
        default=None,
        help="SigLIP encoder layer to visualize (0-26). Omit to average all 27 layers.",
    )
    parser.add_argument(
        "--head-idx",
        type=int,
        default=None,
        help="Attention head to visualize (0-15). Omit to average all 16 heads.",
    )
    parser.add_argument(
        "--layer-aggregation",
        choices=["mean", "rollout"],
        default="mean",
        help="How to aggregate across layers: 'mean' (default) or 'rollout' (Abnar & Zuidema 2020). 'rollout' ignores --layer-idx.",
    )
    args = parser.parse_args()
    main(ckpt_path=args.ckpt_path, traj_dir=args.traj_dir, n_frames=args.n_frames, layer_idx=args.layer_idx, head_idx=args.head_idx, layer_aggregation=args.layer_aggregation)
