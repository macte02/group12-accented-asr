# Settings for running on an Aalto Linux machine (Paniikki). Use it in EVERY new terminal:
#
#     source /l/$(id -un)/group12/scripts/paniikki_env.sh
#
# Everything big lives on the machine's local disk /l/$(id -un): the Python environment, EdAcc's audio,
# the model weights and all outputs. Two reasons:
#   - the network home folder is reached through your login ticket, which can expire after you log
#     out, so an overnight job that writes there can suddenly get "Permission denied";
#   - the local disk is much faster and has room (EdAcc + models + environment are about 30 GB).
# The local disk belongs to THIS machine only and is not backed up: copy results home or push them
# to git in the morning.

# Local disk folder: /l/<username> where students may write there, otherwise /var/tmp/<username>
# (same local disk on Paniikki; survives reboots). Set WORK yourself to override.
# id -un, not $USER: on Aalto desktops $USER can be your email address instead of your username.
if [ -z "${WORK:-}" ]; then
  for base in /l /var/tmp; do
    if mkdir -p "$base/$(id -un)" 2>/dev/null; then
      WORK="$base/$(id -un)"
      break
    fi
  done
fi
export WORK
export HF_HOME="$WORK/hf"                # EdAcc audio and Hugging Face models
export XDG_CACHE_HOME="$WORK/cache"      # Whisper model files (and other caches)
export TORCH_HOME="$WORK/torch"
export PIP_CACHE_DIR="$WORK/pip"
export PYTHONNOUSERSITE=1                # ignore Python packages installed in the network home folder
export TOKENIZERS_PARALLELISM=false

if [ -f "$WORK/venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$WORK/venv/bin/activate"
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less wasted GPU memory on the 10 GB cards
