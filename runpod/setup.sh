#!/bin/bash
set -e
cd "$(dirname "$0")/.."

echo "installing deps..."
pip install -q transformers peft accelerate numpy pillow vizdoom

if [ -f .hf_token ]; then
  set -a
  source ./.hf_token
  set +a
fi

echo "downloading model weights (16GB)..."
python - <<'PYEOF'
from huggingface_hub import snapshot_download
p = snapshot_download("google/gemma-4-E4B-it")
import os
sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(p) for f in fn)
print(f"model ready at {p} ({sz/1e9:.1f} GB)")
PYEOF

python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "setup complete"
