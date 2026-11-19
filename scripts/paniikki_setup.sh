#!/usr/bin/env bash
# One-time setup on an Aalto Linux machine (Paniikki), run from the repo folder on the local disk:
#
#     bash scripts/paniikki_setup.sh
#
# If `nvidia-smi` shows "CUDA Version: 11.x", use the older PyTorch build instead:
#     TORCH_INDEX=https://download.pytorch.org/whl/cu118 bash scripts/paniikki_setup.sh
#
# Safe to run again: an existing environment is reused.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/paniikki_env.sh         # picks the local disk folder (WORK)
if [ -z "${WORK:-}" ] || ! mkdir -p "$WORK"; then
  echo "No writable local disk folder found; set one, e.g.:  export WORK=/var/tmp/\$(id -un)"
  exit 1
fi
chmod 700 "$WORK"                      # shared local folders are readable by everyone by default
echo "local disk folder: $WORK"
if [ ! -f "$WORK/venv/bin/activate" ]; then
  python3 -m venv "$WORK/venv"
fi
source scripts/paniikki_env.sh         # now activates the new environment

pip install --upgrade pip
pip install torch --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
pip install -r requirements.txt

python - <<'EOF'
import torch
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU OK: {p.name}, {p.total_memory / 2**30:.0f} GB")
else:
    print("PROBLEM: PyTorch cannot see a GPU. Check nvidia-smi and the TORCH_INDEX note at the top of this script.")
EOF
python -m pytest -q tests
echo "setup done. In every new terminal:  source $WORK/group12/scripts/paniikki_env.sh"
