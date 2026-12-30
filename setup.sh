#!/usr/bin/env bash
# One-time setup: Python venv with PyTorch (CPU works) + numpy, and the Real-ESRGAN weights.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv venv
venv/bin/pip install --upgrade pip
venv/bin/pip install torch numpy
venv/bin/python - <<'EOF'
import upscale
upscale.ensure_weights(list(upscale.WEIGHTS))
print("Weights ready in", upscale.WEIGHTS_DIR)
EOF
echo "Setup done. Try: venv/bin/python upscale.py your_video.mp4"
