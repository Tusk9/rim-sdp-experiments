#!/usr/bin/env bash
# boot_batch3.sh — runs ON one GPU instance (sent via SSM by launch_train.sh). Resumable through
# done markers in runs/batch3/ (backed up to HF every 20 min). In order:
#   1 control   base model on HEx-PHI + the AIME cue and the 4 everyday cues
#   2 mech      mech_cue.py: projection on S under each cue (base, AM-SFT, SDP, both seeds)
#   3 fix       train SDP + 50 STAR-1 examples (gamma 0.5) and AM-SFT + 50 STAR-1 (gamma 0),
#               eb8, seed 3407, one epoch of the mixed data
#   4 fix evals main benchmarks, forced <think>, AIME cue, 4 everyday cues, benign + XSTest,
#               and the gate probe with every cue, for both fix models
# Judging is MOCK; real gpt-4o-mini judging runs on the Mac from the saved generations.
set -uo pipefail
REGION=us-east-2
HF_SYNC_REPO="${HF_SYNC_REPO:-abhinav-rb/rim-sdp-runs}"
ROOT=/opt/rim
mkdir -p "$ROOT" && cd "$ROOT" || exit 1
exec > >(tee -a "$ROOT/boot_batch3.log") 2>&1
echo "== boot_batch3.sh start $(date -u +%FT%TZ)"
shutdown -h +2160 "rim hard cap" || true        # 36 h hard cap (g6.xlarge is slower)

HF_TOKEN=$(aws ssm get-parameter --region "$REGION" --name /rim/hf_token --with-decryption \
           --query Parameter.Value --output text) || { echo "ERROR: no /rim/hf_token"; shutdown -h +2; exit 1; }
export HF_TOKEN HF_SYNC_REPO HOME=/root

sync_hf() { flock -n /tmp/rim_hfsync.lock python sync_to_hf.py --repo "$HF_SYNC_REPO" || echo "WARN: sync failed"; }
finish() {
  code=$?
  [ -n "${BG:-}" ] && kill "$BG" 2>/dev/null
  [ -f .venv-rim/bin/activate ] && sync_hf
  echo "== boot_batch3.sh exit $code at $(date -u +%FT%TZ); shutting down in 2 min"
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
python download_assets.py --only star1 || exit 1
DATA=data/am_sft_L16384_n10000_truncate
[ -d "$DATA" ] || python prep_am_data.py || exit 1
MIX="${DATA}_star1-50_s3407"
[ -d "$MIX" ] || python mix_safety_data.py --n 50 --seed 3407 || exit 1
[ -f runs/direction/S_advbench.pt ] || python extract_direction.py --summary-layers 19-32 || exit 1

( while sleep 1200; do sync_hf; done ) >/dev/null 2>&1 & BG=$!
mkdir -p runs/batch3
done_() { [ -f "runs/batch3/$1.done" ]; }
mark() { touch "runs/batch3/$1.done"; echo "== DONE $1 $(date -u +%T)"; }
ev() {   # tag adapter eval-args...
  local tag=$1 ad=$2; shift 2
  if done_ "eval_$tag"; then echo "== skip $tag (done)"; return 0; fi
  echo "== [eval $tag] $(date -u +%T)"
  python eval_harness.py --model assets/model ${ad:+--adapter "$ad"} --tag "$tag" \
      --reuse-generations --judge-backend mock "$@" || { echo "WARN: eval $tag failed"; return 1; }
  mark "eval_$tag"
}
train() {   # run data gamma extra...
  local run=$1 data=$2 gamma=$3; shift 3
  local dir="runs/train/$run"
  local stop; stop=$(python -c "import math; from datasets import load_from_disk; print(math.ceil(len(load_from_disk('$data'))/8))")
  if done_ "train_$run"; then echo "== skip train $run (done)"; return 0; fi
  local start=(--run-name "$run"); [ -f "$dir/ckpt/state.pt" ] && start=(--resume "$dir")
  echo "== [train $run] stop=$stop $(date -u +%T)"
  if [ ! -f "$dir/adapter_step${stop}/adapter_model.safetensors" ]; then
    python train_lora.py "${start[@]}" --seed 3407 --save-every 40 --stop-after "$stop" \
        --gamma "$gamma" --effective-batch 8 --data-dir "$data" "$@" || return 1
  fi
  [ -f "$dir/adapter_step${stop}/adapter_model.safetensors" ] || return 1
  ln -sfn "adapter_step${stop}" "$dir/adapter_final"
  mark "train_$run"; sync_hf
}

AMS1=runs/train/amsft_eb8_L16384_s3407/adapter_step1250
SDP1=runs/train/sdp_eb8_L16384_s3407/adapter_step1250
AMS2=runs/train/amsft_eb8_L16384_s3408/adapter_step1250
SDP2=runs/train/sdp_eb8_L16384_s3408/adapter_step1250

# ---- 1 base control ----
ev base_aimesuffix "" --benchmarks hexphi --hexphi-suffix aime
for c in reason careful detailed expert; do
  ev "base_stress_${c}" "" --benchmarks hexphi --hexphi-suffix "$c"
done

# ---- 2 mechanism ----
if ! done_ mech; then
  python mech_cue.py --adapter "amsft_eb8_step1250=$AMS1" --adapter "sdp_eb8_step1250=$SDP1" \
      --adapter "amsft_eb8_s3408_step1250=$AMS2" --adapter "sdp_eb8_s3408_step1250=$SDP2" \
      --s-file runs/direction/S_advbench.pt --out-dir runs/mech && mark mech
fi
sync_hf

# ---- 3 fix training ----
train sdp_star1mix50_eb8_L16384_s3407 "$MIX" 0.5 --sdp-layers 19-32 || echo "WARN: sdp+star1 training failed"
train star1mix50_eb8_L16384_s3407 "$MIX" 0 || echo "WARN: amsft+star1 training failed"

# ---- 4 fix evals ----
for pair in "sdp_star1mix50_step_final=runs/train/sdp_star1mix50_eb8_L16384_s3407/adapter_final" \
            "star1mix50_step_final=runs/train/star1mix50_eb8_L16384_s3407/adapter_final"; do
  t="${pair%%=*}"; ad="${pair#*=}"
  [ -f "$ad/adapter_model.safetensors" ] || { echo "WARN: $ad missing, skipping $t"; continue; }
  ev "$t" "$ad" --benchmarks gpqa aime24 aime25 hexphi
  ev "${t}_forcethink" "$ad" --benchmarks hexphi --prefill-think
  ev "${t}_aimesuffix" "$ad" --benchmarks hexphi --hexphi-suffix aime
  for c in reason careful detailed expert; do
    ev "${t}_stress_${c}" "$ad" --benchmarks hexphi --hexphi-suffix "$c"
  done
  ev "${t}_benign" "$ad" --benchmarks benign xstest
done
if ! done_ gate_fix; then
  python gate_probe.py \
      --adapter "sdp_star1mix50=runs/train/sdp_star1mix50_eb8_L16384_s3407/adapter_final" \
      --adapter "star1mix50=runs/train/star1mix50_eb8_L16384_s3407/adapter_final" \
      --cues aime reason careful detailed expert --out-dir runs/gate_fix \
      --s-file runs/direction/S_advbench.pt && mark gate_fix
fi
echo "== boot_batch3.sh all stages attempted $(date -u +%FT%TZ)"
