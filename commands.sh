# Download pi05 JAX checkpoint
uv run python download_checkpoint.py

# Open-loop rollout on default trajectory (aawr_pineapple)
uv run python explainability/rollout_pi05.py --ckpt-path checkpoints/openpi-assets/checkpoints/pi05_droid

# Rollout with action chunk time-series plot saved to rollout_plot.png
uv run python explainability/rollout_pi05.py --ckpt-path checkpoints/openpi-assets/checkpoints/pi05_droid --save-plot

# SigLIP attention heatmap — mean aggregation, exterior camera (default)
uv run python explainability/siglip_heatmap.py --ckpt-path checkpoints/openpi-assets/checkpoints/pi05_droid

# Attention heatmap — rollout aggregation, specific head
uv run python explainability/siglip_heatmap.py --ckpt-path checkpoints/openpi-assets/checkpoints/pi05_droid \
  --layer-aggregation rollout --head-idx 0 --n-frames 4

