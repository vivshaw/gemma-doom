#!/bin/bash
set -e
cd "$(dirname "$0")/.."

export HF_HOME=/workspace/.hf
export HF_HUB_OFFLINE=0
mkdir -p "$HF_HOME"

echo "installing deps (from pyproject.toml - single source of truth)..."
pip install -q -e .

if [ -f .hf_token ]; then
  set -a
  source ./.hf_token
  set +a
fi

echo "warmup load (kernels on, trust bypassed - resolves and caches hub kernels)..."
python3 - <<'PYEOF'
import torch
torch.set_grad_enabled(False)
import sys
sys.path.insert(0, ".")
from transformers import AutoModelForImageTextToText
try:
    import kernels
    use_kernels = True
except ImportError:
    use_kernels = False
m = AutoModelForImageTextToText.from_pretrained(
    "google/gemma-4-E4B-it",
    dtype=torch.bfloat16,
    use_kernels=use_kernels,
    allow_all_kernels=use_kernels,
    attn_implementation={"language_model": "sdpa", "vision_tower": "sdpa", "audio_tower": "eager"},
).to("cuda")
print("WARM_OK kernels=%s" % use_kernels)
PYEOF

python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "setup complete"
