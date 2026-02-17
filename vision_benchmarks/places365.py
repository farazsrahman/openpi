#!/usr/bin/env python3
"""
Minimal: run a Big-Vision encoder on Places365 (TFDS places365_small).

Usage:
  python run_bv_encoder_places365.py --tfds_data_dir ~/tensorflow_datasets --num_batches 5
"""

import argparse
import os
import sys
import numpy as np
import ml_collections
import tensorflow as tf
import tensorflow_datasets as tfds
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import matplotlib.pyplot as plt

import big_vision.models.proj.image_text.two_towers as siglip_tt
from big_vision.models import vit as bv_vit


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tfds_data_dir", type=str, default="data")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_batches", type=int, default=5)
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--resize", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)

    # Smallest "normal" ViT in big_vision: Ti/16, with a convenient init alias.
    p.add_argument("--variant", type=str, default="Ti/16")
    p.add_argument("--init", type=str, default="howto-i21k-Ti/16")  # change if you want
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate for classifier head")
    return p.parse_args()


def preprocess(ex, resize, crop):
    img = ex["image"]  # uint8 [H,W,3]
    label = ex["label"]
    img = tf.image.convert_image_dtype(img, tf.float32)  # [0,1]
    img = tf.image.resize(img, [resize, resize], antialias=True)
    img = tf.image.resize_with_crop_or_pad(img, crop, crop)

    # Many Big-Vision ViT checkpoints expect [-1,1] inputs.
    img = (img - 0.5) / 0.5
    img.set_shape([crop, crop, 3])
    return {"image": img, "label": label}

def build_siglip():
    # 1) Build the same config style as the SigLIP demo (image tower = vit, map pooling)
    cfg = ml_collections.ConfigDict()
    cfg.image_model = "vit"
    cfg.text_model = "proj.image_text.text_transformer"  # unused if we don't pass text
    cfg.image = dict(variant="B/16", pool_type="map")     # pick your SigLIP vision size
    cfg.text  = dict(variant="B", vocab_size=32_000)      # placeholder unless you use text
    cfg.out_dim = (None, 768)                             # key bit: image_out_dim=None

    ckpt = "vision_benchmarks/checkpoints/siglip_jax_224.npz"  # example

    # 2) Load checkpoint via two_towers loader; grab ONLY the img params
    params = siglip_tt.load(init_params=None, init_files=ckpt, model_cfg=cfg)
    img_params = params["img"]

    # 3) Instantiate the vision tower alone, and run it
    img_encoder = bv_vit.Model(num_classes=None, variant="B/16", pool_type="gap")

    @jax.jit
    def encode(batch):
        feats, _ = img_encoder.apply({"params": img_params}, batch, train=False)
        # Optional: normalize (useful for CLIP/SigLIP-like usage)
        feats = feats / (jnp.linalg.norm(feats, axis=-1, keepdims=True) + 1e-6)
        return feats

    return img_encoder, img_params, encode

def build_pizero_siglip(checkpoint_path: str = "checkpoints/pi0_base/params"):
    """Build openpi SigLIP vision tower from a π0 checkpoint. Same interface as build_siglip."""
    from openpi.models import model as _model
    from openpi.models import gemma as _gemma
    import openpi.models.siglip as _siglip
    from openpi.shared import download as _download

    paligemma_config = _gemma.get_config("gemma_2b")
    path = _download.maybe_download(checkpoint_path)
    full_params = _model.restore_params(path, restore_type=np.ndarray)

    pg = full_params["PaliGemma"]
    img_state = pg["img"]
    img_params = img_state.get("params", img_state)

    img_encoder = _siglip.Module(
        num_classes=paligemma_config.width,
        variant="So400m/14",
        pool_type="gap",
        scan=True,
        dtype_mm="bfloat16",
    )

    @jax.jit
    def encode(batch):
        _, out = img_encoder.apply({"params": img_params}, batch, train=False)
        return out['head_input'], out

    return img_encoder, img_params, encode

def build_classification_head(type: str = "linear", n_classes: int = 365, feat_dim: int = 768):
    """Builds a simple linear classification head and returns its instance and parameters."""

    class LinearHead(nn.Module):
        num_classes: int
        feat_dim: int

        @nn.compact
        def __call__(self, x):
            # x: [batch, feat_dim]
            logits = nn.Dense(self.num_classes)(x)
            return logits

    if type == "linear":
        head = LinearHead(num_classes=n_classes, feat_dim=feat_dim)
    else:
        raise ValueError(f"Unknown classification head type '{type}'")

    # Dummy input for initializing parameters
    dummy_input = jnp.zeros((1, feat_dim), dtype=jnp.float32)
    params = head.init(jax.random.PRNGKey(0), dummy_input)["params"]

    # Loss: mean cross-entropy over the batch (only over head params; encoder is frozen).
    # Return logits as aux so we can reuse them and avoid a second forward.
    def head_loss(head_params, feats, labels):
        logits = head.apply({"params": head_params}, feats)
        loss = jnp.mean(
            optax.softmax_cross_entropy_with_integer_labels(logits, labels)
        )
        return loss, logits

    return head, params, head_loss


def run_linear_head(encode, feat_dim, batches, args):
    """Run linear head training over the given batches. Returns (acc1_list, acc5_list)."""
    head, head_params, head_loss = build_classification_head(feat_dim=feat_dim)
    tx = optax.adam(args.lr)
    opt_state = tx.init(head_params)

    @jax.jit
    def update_step(head_params, opt_state, feats, labels):
        (loss, logits), grads = jax.value_and_grad(head_loss, has_aux=True)(
            head_params, feats, labels
        )
        updates, new_opt_state = tx.update(grads, opt_state, head_params)
        new_head_params = optax.apply_updates(head_params, updates)
        return new_head_params, new_opt_state, loss, logits

    acc1_list, acc5_list = [], []
    device = _check_jax_gpu()
    for i, batch in enumerate(batches):
        with jax.default_device(device):
            imgs = jnp.asarray(batch["image"])
            labels = jnp.asarray(batch["label"])
            raw = encode(imgs)
            feats = raw[0] if isinstance(raw, tuple) else raw
            feats = jax.block_until_ready(feats)
            head_params, opt_state, loss, logits = jax.block_until_ready(
                update_step(head_params, opt_state, feats, labels)
            )
        labels_np = np.asarray(batch["label"])
        logits_np = np.asarray(logits)
        preds = logits_np.argmax(axis=-1)
        acc1 = 100.0 * (preds == labels_np).sum() / len(labels_np)
        top5 = np.argsort(logits_np, axis=-1)[:, -5:]
        acc5 = 100.0 * (top5 == labels_np[:, None]).any(axis=1).sum() / len(labels_np)
        acc1_list.append(acc1)
        acc5_list.append(acc5)
    return acc1_list, acc5_list


def _check_jax_gpu():
    """Check if JAX has GPU support and return the default device to use."""
    backend = jax.default_backend()
    gpu_devices = jax.devices("gpu")
    has_gpu = backend == "gpu" and len(gpu_devices) > 0
    if has_gpu:
        print(f"JAX GPU: yes (backend={backend}, devices={len(gpu_devices)})", file=sys.stderr)
        return gpu_devices[0]
    print("JAX GPU: no (using CPU)", file=sys.stderr)
    cpu_devices = jax.devices("cpu")
    if len(cpu_devices) > 0:
        return cpu_devices[0]
    return None

def main():

    args = parse_args()
    tf.get_logger().setLevel("ERROR")

    os.makedirs(args.tfds_data_dir, exist_ok=True)

    # Ensure dataset is downloaded/prepared (no-op if cached).
    builder = tfds.builder("places365_small", data_dir=args.tfds_data_dir)
    builder.download_and_prepare()
    class_names = builder.info.features["label"].names

    ds = tfds.load(
        "places365_small",
        split="validation",
        data_dir=args.tfds_data_dir,
        shuffle_files=False,
        as_supervised=False,
    )

    ds = ds.map(lambda ex: preprocess(ex, args.resize, args.image_size),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(args.batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    tfit = tfds.as_numpy(ds)
    it = iter(tfit)
    batches = [next(it) for _ in range(args.num_batches)]

    # Standard SigLIP (feat_dim=768)
    print("Building standard SigLIP...")
    _, _, encode_std = build_siglip()
    print("Running linear head (standard SigLIP)...")
    acc1_std, acc5_std = run_linear_head(encode_std, feat_dim=768, batches=batches, args=args)
    for i, (a1, a5) in enumerate(zip(acc1_std, acc5_std)):
        print(f"[standard batch {i:02d}] acc@1={a1:.2f}% acc@5={a5:.2f}%")

    # PiZero SigLIP (feat_dim=1152)
    print("Building PiZero SigLIP...")
    _, _, encode_pizero = build_pizero_siglip()
    print("Running linear head (PiZero SigLIP)...")
    acc1_pizero, acc5_pizero = run_linear_head(encode_pizero, feat_dim=1152, batches=batches, args=args)
    for i, (a1, a5) in enumerate(zip(acc1_pizero, acc5_pizero)):
        print(f"[pizero batch {i:02d}] acc@1={a1:.2f}% acc@5={a5:.2f}%")

    # Pi05 SigLIP (feat_dim=1152)
    print("Building Pi05 SigLIP...")
    _, _, encode_pi05 = build_pizero_siglip('checkpoints/pi05_base/params')
    print("Running linear head (Pi05 SigLIP)...")
    acc1_pi05, acc5_pi05 = run_linear_head(encode_pi05, feat_dim=1152, batches=batches, args=args)
    for i, (a1, a5) in enumerate(zip(acc1_pi05, acc5_pi05)):
        print(f"[pi05 batch {i:02d}] acc@1={a1:.2f}% acc@5={a5:.2f}%")

    # Use scienceplots for pretty matplotlib formatting
    import scienceplots
    plt.style.use(['science', 'grid', 'notebook', 'bright'])
    color_std, color_pizero, color_pi05 = "#0571b0", "#ca0020", "#008000"  # scienceplots-friendly colors

    # Plot acc@1 and acc@5: standard=blue, pizero=red, pi05=green
    steps = np.arange(len(acc1_std))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(steps, acc1_std, color=color_std, label="SigLIP", linewidth=2, marker="o", markersize=4)
    ax1.plot(steps, acc1_pizero, color=color_pizero, label="PiZero SigLIP", linewidth=2, marker="s", markersize=4)
    ax1.plot(steps, acc1_pi05, color=color_pi05, label="Pi05 SigLIP", linewidth=2, marker="D", markersize=4)
    ax1.set_xlabel("Batch", fontsize=13)
    ax1.set_ylabel("Acc@1 (%)", fontsize=13)
    ax1.set_title("Acc@1", fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.5, linestyle='--')

    ax2.plot(steps, acc5_std, color=color_std, label="SigLIP", linewidth=2, marker="o", markersize=4)
    ax2.plot(steps, acc5_pizero, color=color_pizero, label="PiZero SigLIP", linewidth=2, marker="s", markersize=4)
    ax2.plot(steps, acc5_pi05, color=color_pi05, label="Pi05 SigLIP", linewidth=2, marker="D", markersize=4)
    ax2.set_xlabel("Batch", fontsize=13)
    ax2.set_ylabel("Acc@5 (%)", fontsize=13)
    ax2.set_title("Acc@5", fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.5, linestyle='--')

    plt.suptitle("Linear Head Accuracy (%): Places365", fontsize=16, fontweight='semibold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path = os.path.join(os.path.dirname(__file__), "places365_linear_head.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved plot to {out_path}")
    plt.show()





def build_cosine_table(feats_batch, labels_batch, class_names):

    # Cosine similarity table for first 8 images of last batch
    n = 8
    feats_8 = feats_batch[:n]  # [8, D]
    labels_8 = labels_batch[:n]  # [8]
    # feats are already L2-normalized, so cosine sim = dot product
    cos_sim = np.dot(feats_8, feats_8.T)  # [8, 8]

    # Build table with row/column labels (text class names)
    label_width = 22
    col_width = 12

    def fmt_label(lid, width=label_width):
        name = class_names[int(lid)]
        if len(name) > width:
            return name[: width - 2] + ".."
        return name

    header = "".ljust(label_width) + " |" + "".join(
        fmt_label(l, col_width).rjust(col_width) for l in labels_8
    )
    sep = "-" * len(header)
    print("\nCosine similarity (8x8) for first 8 images of last batch:")
    print(sep)
    print(header)
    print(sep)
    for r in range(n):
        row_str = fmt_label(labels_8[r]).ljust(label_width) + " |"
        for c in range(n):
            row_str += f"{cos_sim[r, c]:+.4f}".rjust(col_width)
        print(row_str)
    print(sep)



if __name__ == "__main__":
    main()