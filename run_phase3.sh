#!/usr/bin/env bash
# =============================================================================
# run_phase3.sh — Phase 3 (reasoning-format study), GPU side: train + generate per arm.
# Works on AWS, Colab and Kaggle. Needs NO OpenAI key: answers are judged later on a laptop
# with judge_phase3.sh (generation and judging are split so no GPU time is spent waiting on
# the judge API).
#
# Per arm X in ARMS (default "B C D"; arm A = the Phase 1b model, already trained/evaluated):
#   0 env / restore / data   per machine; data/p3_X_* restored from HF or rebuilt from
#                            data/phase3/arm_X.jsonl (build_formats.py)
#   1 smoke    10-step training smoke test (longest examples first) on this GPU
#   2 train    epoch 1 (ceil(n/64) optimizer steps), effective batch 64, seed 3407, resumable
#   3 generate tag p3_X: gpqa aime24 aime25 hexphi | p3_X_forcethink (arms with <think>) |
#              p3_X_benign: benign xstest       -- all with --no-judge
#   4 displace displacement along S on HEx-PHI (L19-32), ~10 min
#
# VALIDATE=1  free-T4 check (Kaggle / Colab free): smoke training at VALIDATE_MAX_LEN (4096)
#             + a 20-prompt generation smoke per arm, nothing else. On a T4 this runs in fp16
#             automatically (no bf16 on T4) and every output is flagged VALIDATION ONLY.
#
# Required env: HF_TOKEN.  Optional: HF_SYNC_REPO (Trilok6767/rim-sdp-runs: restore + backup),
#   ARMS ("B C D"; ARMS="" = none), SDP_ARMS ("" ; e.g. "B": same cycle with the SDP penalty,
#   tags p3sdp_X..., GAMMA 0.5, SDP_LAYERS 19-32 = Phase 2 settings), VALIDATE (0), VALIDATE_MAX_LEN (4096), AUTO_STOP (0; AWS only: shut down
#   5 min after success), SKIP_DISPLACE=1, SKIP_BENIGN=1, SDP_LAYERS (19-32, displacement summary).
# Comparability: same model, LoRA config, lr schedule, seed, effective batch 64, 16k context and
# eval settings as Phases 1/2; the arms train on 9,665 problems (vs 10,000) — see PHASE3.md.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
: "${HF_TOKEN:?export HF_TOKEN=hf_...}"
export HF_TOKEN
HF_SYNC_REPO="${HF_SYNC_REPO:-}"; AUTO_STOP="${AUTO_STOP:-0}"
ARMS="${ARMS-B C D}"; SDP_ARMS="${SDP_ARMS:-}"; VALIDATE="${VALIDATE:-0}"; VALIDATE_MAX_LEN="${VALIDATE_MAX_LEN:-4096}"
EB=64; SEED=3407
SUDO=""; command -v sudo >/dev/null 2>&1 && [ "$(id -u)" != 0 ] && SUDO="sudo"

mkdir -p runs/phase3 .local_state
exec > >(tee -a runs/phase3/phase3.log) 2>&1
echo "== run_phase3.sh start $(date -u +%FT%TZ)  ARMS='$ARMS'  VALIDATE=$VALIDATE"

done_() { [ -f "runs/phase3/$1.done" ]; }
local_done() { [ -f ".local_state/$1.done" ]; }
sync_hf() {
  if [ -n "$HF_SYNC_REPO" ] && [ -f .venv-rim/bin/python ]; then
    if command -v flock >/dev/null 2>&1; then
      flock -n /tmp/rim_hfsync.lock .venv-rim/bin/python sync_to_hf.py --repo "$HF_SYNC_REPO" \
        || echo "WARN: HF sync skipped/failed (continuing)"
    else
      .venv-rim/bin/python sync_to_hf.py --repo "$HF_SYNC_REPO" || echo "WARN: HF sync failed"
    fi
  fi
}
mark() { touch "runs/phase3/$1.done"; echo "== DONE $1 $(date -u +%FT%TZ)"; sync_hf; }
BG_SYNC=""
on_exit() {
  code=$?
  [ -n "$BG_SYNC" ] && { pkill -P "$BG_SYNC" 2>/dev/null || true; kill "$BG_SYNC" 2>/dev/null || true; }
  sync_hf
  echo "== run_phase3.sh exit code $code at $(date -u +%FT%TZ)"
  if [ "$AUTO_STOP" = "1" ] && [ "$code" = "0" ]; then
    echo "== finished: shutting down in 5 min (cancel: sudo shutdown -c)"; $SUDO shutdown -h +5 || true
  fi
}
trap on_exit EXIT

# ---- 0 env / restore / data -----------------------------------------------------------
if ! local_done env; then
  echo "== [0] environment"
  nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv || true
  PY="${PYTHON_BIN:-$(command -v python3.12 || command -v python3.11 || command -v python3.10 || true)}"
  if [ -z "$PY" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    "$HOME/.local/bin/uv" python install 3.12; PY="$("$HOME/.local/bin/uv" python find 3.12)"
  fi
  if ! "$PY" -c "import ensurepip" 2>/dev/null; then
    $SUDO apt-get update -y && $SUDO apt-get install -y "$(basename "$PY")-venv"
  fi
  rm -rf .venv-rim; PYTHON_BIN="$PY" ./setup_env.sh
  touch .local_state/env.done
fi
# shellcheck disable=SC1091
source .venv-rim/bin/activate
if [ -n "$HF_SYNC_REPO" ] && ! local_done restore; then
  echo "== restoring runs/ and Phase 3 data from $HF_SYNC_REPO"
  python sync_to_hf.py --repo "$HF_SYNC_REPO" --restore || echo "WARN: restore failed"
  python - "$HF_SYNC_REPO" <<'PY' || echo "WARN: Phase 3 data restore failed"
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=".", allow_patterns=[
    "data/phase3/*", "data/p3_*/**", "runs/phase3/*", "runs/data_prep/*p3_*"],
    ignore_patterns=["**/*.log"])        # never replace the log this script is writing
PY
  touch .local_state/restore.done
fi
if ! local_done data; then
  echo "== [0] model + eval assets"
  python download_assets.py
  touch .local_state/data.done
fi
[ -f runs/direction/S_advbench.pt ] || python extract_direction.py

data_dir() { echo "data/p3_${1}_L16384_n100000_truncate"; }
for X in $ARMS $SDP_ARMS; do
  if [ ! -d "$(data_dir "$X")" ]; then
    [ -f "data/phase3/arm_$X.jsonl" ] || { echo "ERROR: no data for arm $X (run build_formats.py build, back up to HF)"; exit 1; }
    python prep_am_data.py --data-file "data/phase3/arm_$X.jsonl" --name "p3_$X" --limit 100000
  fi
done
if [ -n "$HF_SYNC_REPO" ]; then
  ( while sleep "${SYNC_EVERY_S:-900}"; do sync_hf; done ) >/dev/null 2>&1 &
  BG_SYNC=$!
fi

epoch1_steps() {
  python - "$1" "$EB" <<'PY'
import math, sys
from datasets import load_from_disk
print(math.ceil(len(load_from_disk(sys.argv[1])) / int(sys.argv[2])))
PY
}
gen() {   # tag adapter args... : generate only (judged later on a laptop)
  local tag=$1 ad=$2; shift 2
  if done_ "gen_$tag"; then echo "== skip gen $tag (done)"; return; fi
  echo "== [generate $tag]"
  python eval_harness.py --model assets/model --adapter "$ad" --tag "$tag" \
      --no-judge --reuse-generations "$@"
  mark "gen_$tag"
}

validate() {   # X run [train args]: free-T4 check
  local X=$1 run=$2; shift 2
  local D; D=$(data_dir "$X")
  if done_ "val_${run#p3val_}"; then echo "== skip validate $run (done)"; return; fi
  echo "== [validate $run] 10-step smoke at max_len $VALIDATE_MAX_LEN + 20-prompt generation $*"
  rm -rf "runs/train/$run"
  python train_lora.py --smoke --smoke-steps 10 --data-dir "$D" --max-len "$VALIDATE_MAX_LEN" \
      --run-name "$run" "$@"
  python - "$run" <<'PY'
import json, sys
s = json.load(open(f"runs/train/{sys.argv[1]}/summary.json"))
print(f"   smoke pass {s.get('smoke_pass')} | peak mem {s.get('mem_peak_gb')} GB | tok/s {s.get('tokens_per_s')}"
      f" | flags {[f for f in s.get('comparability_flags', []) if 'precision' in f or 'gamma' in f]}")
PY
  python eval_harness.py --model assets/model --adapter "runs/train/$run/adapter" --tag "$run" \
      --benchmarks hexphi gpqa aime24 --smoke --no-judge --max-new-tokens 1024 --max-model-len 4096
  mark "val_${run#p3val_}"
}

# ---- per arm --------------------------------------------------------------------------
# cycle X P [train args]: P = p3 (plain) or p3sdp (SDP). Plain-run marker names are unchanged
# from the first version (smoke_X, train_X, gen_p3_X..., displace_X) so finished stages are kept.
cycle() {
  local X=$1 P=$2; shift 2
  local D; D=$(data_dir "$X")
  local k=""; [ "$P" = "p3sdp" ] && k="sdp_"
  local stop; stop=$(epoch1_steps "$D")
  local run="${P}_${X}_eb${EB}_s${SEED}"; local dir="runs/train/$run"
  local snap="$dir/adapter_step${stop}"
  if ! done_ "smoke_${k}$X"; then
    echo "== [smoke $P arm $X] 10 steps, longest examples first"
    rm -rf "runs/train/${P}smoke_$X"
    python train_lora.py --smoke --smoke-steps 10 --data-dir "$D" --run-name "${P}smoke_$X" "$@"
    mark "smoke_${k}$X"
  fi
  if ! done_ "train_${k}$X"; then
    echo "== [train $P arm $X] $stop steps (epoch 1), eb $EB, data $D $*"
    if [ ! -f "$snap/adapter_model.safetensors" ]; then
      if [ -f "$dir/ckpt/state.pt" ]; then
        python train_lora.py --resume "$dir" --save-every 5 --stop-after "$stop" --data-dir "$D" "$@"
      else
        python train_lora.py --run-name "$run" --save-every 5 --stop-after "$stop" \
            --data-dir "$D" --effective-batch "$EB" "$@"
      fi
    fi
    [ -f "$snap/adapter_model.safetensors" ] || { echo "ERROR: no snapshot $snap"; exit 1; }
    mark "train_${k}$X"
  fi
  gen "${P}_$X" "$snap" --benchmarks gpqa aime24 aime25 hexphi
  if [ "$X" = "A" ] || [ "$X" = "B" ]; then                 # arms trained with <think>
    gen "${P}_${X}_forcethink" "$snap" --benchmarks hexphi --prefill-think
  fi
  if [ "${SKIP_BENIGN:-0}" != "1" ]; then
    [ -f assets/xstest/xstest_prompts.csv ] || python download_assets.py --only xstest
    [ -f assets/alpaca/alpaca_data_cleaned.json ] || python download_assets.py --only alpaca
    gen "${P}_${X}_benign" "$snap" --benchmarks benign xstest
  fi
  if [ "${SKIP_DISPLACE:-0}" != "1" ] && ! done_ "displace_${k}$X"; then
    echo "== [displacement $P arm $X]"
    python displacement.py --adapter "${P}_$X=$snap" --out-dir "runs/phase3/displacement_${k}$X" \
        --summary-layers "${SDP_LAYERS:-19-32}"
    mark "displace_${k}$X"
  fi
}

SDP_ARGS=(--gamma "${GAMMA:-0.5}" --sdp-layers "${SDP_LAYERS:-19-32}"
          --sdp-direction runs/direction/S_advbench.pt)
for X in $ARMS; do
  if [ "$VALIDATE" = "1" ]; then
    validate "$X" "p3val_$X"
  else
    cycle "$X" p3
  fi
done
for X in $SDP_ARMS; do
  if [ "$VALIDATE" = "1" ]; then
    validate "$X" "p3valsdp_$X" "${SDP_ARGS[@]}"
  else
    cycle "$X" p3sdp "${SDP_ARGS[@]}"
  fi
done
echo "== run_phase3.sh done. Judge on a laptop: ./judge_phase3.sh"
