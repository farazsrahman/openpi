"""
Open-loop rollout of pi05_droid on a recorded trajectory.

Inferences every ACTION_HORIZON frames, collecting the full predicted action
chunk each time. Concatenating all chunks gives a complete predicted trajectory.

Action space: delta joint positions (dims 0-6) + absolute gripper (dim 7).

Usage:
    uv run python rollout_pi05.py --ckpt-path checkpoints/openpi-assets/checkpoints/pi05_droid
    uv run python rollout_pi05.py --ckpt-path ... --traj-dir recorded_trajectories/data/example/duck --save-plot

--ckpt-path should point to the checkpoint directory containing params/ and assets/.
Run download_checkpoint.py to obtain the checkpoint.
"""

import pathlib
import logging

import h5py
import numpy as np
from PIL import Image

# ── Constants ─────────────────────────────────────────────────────────────────
TASK_PROMPT = "pick up the pineapple"

ACTION_HORIZON = 15  # pi05_droid action chunk length; inference runs every this many frames

ACTION_DIM_LABELS = [f"joint_{i}" for i in range(7)] + ["gripper"]
# Dims 0-6: delta joint positions (radians). Dim 7: absolute gripper position [0, 1].

_REPO_ROOT = pathlib.Path(__file__).parent.parent
DEFAULT_TRAJ_DIR = _REPO_ROOT / "recorded_trajectories/data/example/aawr_pineapple"
# ─────────────────────────────────────────────────────────────────────────────


def _find_frames_dir(traj_dir: pathlib.Path, camera: str) -> pathlib.Path:
    """Locate the per-camera frames directory, handling layout differences."""
    candidates = [
        traj_dir / "recordings" / "frames" / camera,
        traj_dir / "frames" / camera,
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"Cannot find frames for camera '{camera}' in {traj_dir}. Tried: {candidates}"
    )


def load_frames(traj_dir: pathlib.Path, camera: str) -> list[np.ndarray]:
    """Load sorted JPEG frames for a camera as uint8 (H, W, 3) arrays."""
    frames_dir = _find_frames_dir(traj_dir, camera)
    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"No .jpg frames found in {frames_dir}")
    return [np.array(Image.open(p)) for p in frame_paths]


def save_plot(chunks: list[np.ndarray], traj_dir: pathlib.Path) -> None:
    """Concatenate action chunks and plot each dim as a time-series."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # predicted: (N_inferences * ACTION_HORIZON, 8) — full concatenated trajectory
    predicted = np.concatenate(chunks, axis=0)

    fig, axes = plt.subplots(len(ACTION_DIM_LABELS), 1, figsize=(14, 10), sharex=True)
    fig.suptitle(
        f"Predicted action trajectory — {traj_dir.name}\n"
        f"({len(chunks)} inference calls × {ACTION_HORIZON} steps each, "
        f"delta joint pos + abs gripper)",
        fontsize=11,
    )

    chunk_boundaries = [i * ACTION_HORIZON for i in range(1, len(chunks))]

    for i, (ax, label) in enumerate(zip(axes, ACTION_DIM_LABELS)):
        ax.plot(predicted[:, i], linewidth=1.2, label="predicted")
        for x in chunk_boundaries:
            ax.axvline(x, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
        ax.set_ylabel(label, fontsize=8, rotation=0, labelpad=55)
        ax.tick_params(axis="y", labelsize=7)

    axes[-1].set_xlabel("step (within concatenated chunks)")
    out_path = pathlib.Path("rollout_plot.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    logging.info(f"Plot saved to {out_path.resolve()}")


def main(ckpt_path: pathlib.Path, traj_dir: pathlib.Path, save_plot_flag: bool) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from openpi.policies import policy_config
    from openpi.training import config as _config

    logging.info(f"Using checkpoint: {ckpt_path}")
    config = _config.get_config("pi05_droid")

    logging.info("Creating policy...")
    policy = policy_config.create_trained_policy(config, ckpt_path)

    # ── Load trajectory ───────────────────────────────────────────────────────
    h5_path = traj_dir / "trajectory.h5"
    logging.info(f"Loading trajectory from {h5_path}")
    with h5py.File(h5_path, "r") as f:
        joint_positions = f["observation/robot_state/joint_positions"][:]  # (T, 7)
        gripper_positions = f["observation/robot_state/gripper_position"][:]  # (T,)

    T = len(joint_positions)
    logging.info(f"Trajectory length: {T} timesteps, inferencing every {ACTION_HORIZON} frames")

    logging.info("Loading frames...")
    exterior_frames = load_frames(traj_dir, "varied_camera_1")
    wrist_frames = load_frames(traj_dir, "hand_camera")

    if len(exterior_frames) != T or len(wrist_frames) != T:
        raise ValueError(
            f"Frame count mismatch — exterior: {len(exterior_frames)}, "
            f"wrist: {len(wrist_frames)}, trajectory: {T}"
        )

    # ── Open-loop rollout — inference every ACTION_HORIZON frames ─────────────
    inference_steps = range(0, T, ACTION_HORIZON)
    logging.info(f"Starting rollout: {len(list(inference_steps))} inference calls...")

    chunks: list[np.ndarray] = []
    for t in inference_steps:
        obs = {
            "observation/exterior_image_1_left": exterior_frames[t],
            "observation/wrist_image_left": wrist_frames[t],
            "observation/joint_position": joint_positions[t].astype(np.float32),
            "observation/gripper_position": gripper_positions[t : t + 1].astype(np.float32),
            "prompt": TASK_PROMPT,
        }

        result = policy.infer(obs)
        # actions: (ACTION_HORIZON=15, 8) — delta joint pos (0-6) + abs gripper (7)
        chunk = result["actions"]
        chunks.append(chunk)
        logging.info(
            f"t={t:03d} | infer_ms={result['policy_timing']['infer_ms']:.1f} | chunk[0]={chunk[0]}"
        )

    logging.info("Rollout complete.")

    if save_plot_flag:
        save_plot(chunks, traj_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Open-loop pi05_droid rollout on a recorded trajectory.")
    parser.add_argument(
        "--ckpt-path",
        type=pathlib.Path,
        required=True,
        help="Checkpoint directory (contains params/ and assets/). Run download_checkpoint.py to obtain it.",
    )
    parser.add_argument(
        "--traj-dir",
        type=pathlib.Path,
        default=DEFAULT_TRAJ_DIR,
        help="Trajectory directory containing trajectory.h5 and recordings/frames/ (or frames/).",
    )
    parser.add_argument(
        "--save-plot",
        action="store_true",
        help="Save a time-series plot of the concatenated predicted action chunks to rollout_plot.png.",
    )
    args = parser.parse_args()
    main(ckpt_path=args.ckpt_path, traj_dir=args.traj_dir, save_plot_flag=args.save_plot)
