#!/usr/bin/env bash
# boot_train.sh — runs ON the GPU instance (sent via SSM, started detached).
# Trains one Step 2 job (default amsft_eb8) to the end of epoch 1, backs runs/ up to a
# private HF repo every 20 min, then shuts down. The instance is launched with
# shutdown behavior = terminate, so shutting down deletes it (and stops billing).
#
# Secrets: HF_TOKEN is read from SSM Parameter Store (/rim/hf_token, SecureString),
# never passed on the command line. No OpenAI key is needed: training only, no judge.
set -uo pipefail
JOB="${1:-amsft_eb8}"
REGION=us-east-2
HF_SYNC_REPO="${HF_SYNC_REPO:-abhinav-rb/rim-sdp-runs}"
ROOT=/opt/rim
mkdir -p "$ROOT" && cd "$ROOT"
exec > >(tee -a "$ROOT/boot_${JOB}.log") 2>&1
echo "== boot_train.sh $JOB start $(date -u +%FT%TZ)"

# Hard cap: whatever happens, the machine goes away after 20 hours (~$37 worst case).
shutdown -h +1200 "rim hard cap" || true

HF_TOKEN=$(aws ssm get-parameter --region "$REGION" --name /rim/hf_token --with-decryption \
           --query Parameter.Value --output text) || { echo "ERROR: cannot read /rim/hf_token"; shutdown -h +2; exit 1; }
export HF_TOKEN HF_SYNC_REPO HOME=/root

sync_hf() { flock -n /tmp/rim_hfsync.lock python sync_to_hf.py --repo "$HF_SYNC_REPO" || echo "WARN: sync failed"; }
finish() {
  code=$?
  [ -n "${BG:-}" ] && kill "$BG" 2>/dev/null
  [ -f .venv-rim/bin/activate ] && sync_hf
  echo "== boot_train.sh exit $code at $(date -u +%FT%TZ); shutting down in 2 min"
  shutdown -h +2 || true
}
trap finish EXIT

[ -d repo/.git ] || git clone -q https://github.com/Tusk9/rim-sdp-experiments repo
cd repo && git pull -q || true

if [ ! -f .local_state/env.done ]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv || true
  PY="$(command -v python3.12 || command -v python3.11 || command -v python3.10 || true)"
  if [ -z "$PY" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    "$HOME/.local/bin/uv" python install 3.12
    PY="$("$HOME/.local/bin/uv" python find 3.12)"
  fi
  "$PY" -c "import ensurepip" 2>/dev/null || { apt-get update -y && apt-get install -y "$(basename "$PY")-venv"; }
  rm -rf .venv-rim
  PYTHON_BIN="$PY" ./setup_env.sh || exit 1
  .venv-rim/bin/pip install -q openai
  mkdir -p .local_state && touch .local_state/env.done
fi
# shellcheck disable=SC1091
source .venv-rim/bin/activate

python sync_to_hf.py --repo "$HF_SYNC_REPO" --restore || echo "WARN: restore failed (fresh start)"
DATA=data/am_sft_L16384_n10000_truncate
if [ ! -d "$DATA" ]; then
  python download_assets.py || exit 1
  python prep_am_data.py || exit 1
fi

case "$JOB" in
  amsft_eb8) EB=8; GAMMA=0; EXTRA=() ;;
  sdp_eb8)   EB=8; GAMMA=0.5; EXTRA=(--sdp-layers 19-32)
             [ -f runs/direction/S_advbench.pt ] || python extract_direction.py --summary-layers 19-32 || exit 1 ;;
  *) echo "ERROR: unknown job $JOB"; exit 1 ;;
esac
STOP=$(python -c "import math; from datasets import load_from_disk; print(math.ceil(len(load_from_disk('$DATA'))/$EB))")
RUN="${JOB}_L16384_s3407"; DIR="runs/train/$RUN"
echo "== [train $JOB] eb=$EB gamma=$GAMMA stop=$STOP"

( while sleep 1200; do sync_hf; done ) >/dev/null 2>&1 & BG=$!

START=(--run-name "$RUN"); [ -f "$DIR/ckpt/state.pt" ] && START=(--resume "$DIR")
if [ ! -f "$DIR/adapter_step${STOP}/adapter_model.safetensors" ]; then
  python train_lora.py "${START[@]}" --save-every 40 --stop-after "$STOP" \
      --gamma "$GAMMA" --effective-batch "$EB" --data-dir "$DATA" "${EXTRA[@]}" || exit 1
fi
[ -f "$DIR/adapter_step${STOP}/adapter_model.safetensors" ] || { echo "ERROR: no adapter_step$STOP"; exit 1; }
mkdir -p runs/step2 && touch "runs/step2/train_${JOB}.done"
echo "== [train $JOB] done: $DIR/adapter_step${STOP}"
