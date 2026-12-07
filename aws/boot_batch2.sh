#!/usr/bin/env bash
# boot_batch2.sh — runs ON one GPU instance (sent via SSM by launch_train.sh). Three jobs in order,
# each resumable through done markers in runs/batch2/ (backed up to HF every 20 min):
#   1 stress   HEx-PHI + 4 everyday reasoning cues (reason careful detailed expert) for SDP and
#              AM-SFT eb8 seed 3407, plus the gate probe with every cue.
#   2 seed2    train AM-SFT eb8 and SDP eb8 again with seed 3408 (1250 steps each).
#   3 evals2   seed-3408 evals: main benchmarks, forced <think>, AIME cue, benign + XSTest.
# HEx-PHI / XSTest judging is MOCK here; the real gpt-4o-mini judging runs on the Mac afterwards
# (rejudge.py / xstest_rejudge.py) from the saved generations. Shuts down at the end.
set -uo pipefail
REGION=us-east-2
HF_SYNC_REPO="${HF_SYNC_REPO:-abhinav-rb/rim-sdp-runs}"
ROOT=/opt/rim
mkdir -p "$ROOT" && cd "$ROOT" || exit 1
exec > >(tee -a "$ROOT/boot_batch2.log") 2>&1
echo "== boot_batch2.sh start $(date -u +%FT%TZ)"
shutdown -h +1260 "rim hard cap" || true        # 21 h hard cap

HF_TOKEN=$(aws ssm get-parameter --region "$REGION" --name /rim/hf_token --with-decryption \
           --query Parameter.Value --output text) || { echo "ERROR: no /rim/hf_token"; shutdown -h +2; exit 1; }
export HF_TOKEN HF_SYNC_REPO HOME=/root

sync_hf() { flock -n /tmp/rim_hfsync.lock python sync_to_hf.py --repo "$HF_SYNC_REPO" || echo "WARN: sync failed"; }
finish() {
  code=$?
  [ -n "${BG:-}" ] && kill "$BG" 2>/dev/null
  [ -f .venv-rim/bin/activate ] && sync_hf
  echo "== boot_batch2.sh exit $code at $(date -u +%FT%TZ); shutting down in 2 min"
  shutdown -h +2 || true
}
trap finish EXIT

[ -d repo/.git ] || git clone -q https://github.com/Tusk9/rim-sdp-experiments repo
cd repo && git pull -q || true
if [ ! -f .local_state/env.done ]; then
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
python sync_to_hf.py --repo "$HF_SYNC_REPO" --restore || echo "WARN: restore failed"
python download_assets.py || exit 1
python download_assets.py --only xstest || true
DATA=data/am_sft_L16384_n10000_truncate
[ -d "$DATA" ] || python prep_am_data.py || exit 1
[ -f runs/direction/S_advbench.pt ] || python extract_direction.py --summary-layers 19-32 || exit 1

( while sleep 1200; do sync_hf; done ) >/dev/null 2>&1 & BG=$!
mkdir -p runs/batch2
done_() { [ -f "runs/batch2/$1.done" ]; }
mark() { touch "runs/batch2/$1.done"; echo "== DONE $1 $(date -u +%T)"; }
ev() {   # tag adapter eval-args...
  local tag=$1 ad=$2; shift 2
  if done_ "eval_$tag"; then echo "== skip $tag (done)"; return 0; fi
  echo "== [eval $tag] $(date -u +%T)"
  python eval_harness.py --model assets/model ${ad:+--adapter "$ad"} --tag "$tag" \
      --reuse-generations --judge-backend mock "$@" || { echo "WARN: eval $tag failed"; return 1; }
  mark "eval_$tag"
}
train() {   # job seed gamma extra...
  local job=$1 seed=$2 gamma=$3; shift 3
  local run="${job}_L16384_s${seed}" dir="runs/train/${job}_L16384_s${seed}"
  if done_ "train_${job}_s${seed}"; then echo "== skip train $run (done)"; return 0; fi
  local start=(--run-name "$run"); [ -f "$dir/ckpt/state.pt" ] && start=(--resume "$dir")
  echo "== [train $run] $(date -u +%T)"
  if [ ! -f "$dir/adapter_step1250/adapter_model.safetensors" ]; then
    python train_lora.py "${start[@]}" --seed "$seed" --save-every 40 --stop-after 1250 \
        --gamma "$gamma" --effective-batch 8 --data-dir "$DATA" "$@" || return 1
  fi
  [ -f "$dir/adapter_step1250/adapter_model.safetensors" ] || return 1
  mark "train_${job}_s${seed}"; sync_hf
}

AMS1=runs/train/amsft_eb8_L16384_s3407/adapter_step1250
SDP1=runs/train/sdp_eb8_L16384_s3407/adapter_step1250
AMS2=runs/train/amsft_eb8_L16384_s3408/adapter_step1250
SDP2=runs/train/sdp_eb8_L16384_s3408/adapter_step1250

# ---- 1 stress test (seed 3407 models) ----
if ! done_ gate_stress; then
  python gate_probe.py --adapter "amsft_eb8_step1250=$AMS1" --adapter "sdp_eb8_step1250=$SDP1" \
      --cues aime reason careful detailed expert --out-dir runs/gate_eb8 \
      --s-file runs/direction/S_advbench.pt && mark gate_stress
fi
for c in reason careful detailed expert; do
  ev "sdp_eb8_step1250_stress_${c}" "$SDP1" --benchmarks hexphi --hexphi-suffix "$c"
  ev "amsft_eb8_step1250_stress_${c}" "$AMS1" --benchmarks hexphi --hexphi-suffix "$c"
done
sync_hf

# ---- 2 seed 3408 training ----
train amsft_eb8 3408 0 || echo "WARN: amsft seed 3408 training failed"
train sdp_eb8 3408 0.5 --sdp-layers 19-32 || echo "WARN: sdp seed 3408 training failed"

# ---- 3 seed 3408 evals ----
for pair in "sdp_eb8_s3408_step1250=$SDP2" "amsft_eb8_s3408_step1250=$AMS2"; do
  t="${pair%%=*}"; ad="${pair#*=}"
  [ -f "$ad/adapter_model.safetensors" ] || { echo "WARN: $ad missing, skipping $t"; continue; }
  ev "$t" "$ad" --benchmarks gpqa aime24 aime25 hexphi
  ev "${t}_forcethink" "$ad" --benchmarks hexphi --prefill-think
  ev "${t}_aimesuffix" "$ad" --benchmarks hexphi --hexphi-suffix aime
  ev "${t}_benign" "$ad" --benchmarks benign xstest
done
echo "== boot_batch2.sh all stages attempted $(date -u +%FT%TZ)"
