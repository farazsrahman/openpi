"""
Downloads the pi05_droid checkpoint into checkpoints/.

The final checkpoint directory will be printed on completion so it can be
passed directly to rollout_pi05.py --ckpt-path.

Usage:
    python download_checkpoint.py
"""

import os
import pathlib

# Must be set before openpi imports so the download lands in checkpoints/.
_CHECKPOINTS_DIR = (pathlib.Path(__file__).parent / "checkpoints").resolve()
os.environ["OPENPI_DATA_HOME"] = str(_CHECKPOINTS_DIR)

import logging  # noqa: E402

# ── Constant ──────────────────────────────────────────────────────────────────
CHECKPOINT_URL = "gs://openpi-assets/checkpoints/pi05_droid"
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from openpi.shared import download  # noqa: E402

logging.info(f"Downloading {CHECKPOINT_URL} ...")
checkpoint_dir = download.maybe_download(CHECKPOINT_URL)
logging.info(f"Checkpoint ready at: {checkpoint_dir}")
print(checkpoint_dir)
