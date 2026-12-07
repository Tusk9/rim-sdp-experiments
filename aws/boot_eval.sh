#!/usr/bin/env bash
# boot_eval.sh — runs ON a GPU instance (sent via SSM, started detached by launch_train.sh).
# Evaluates base, AM-SFT eb8 and SDP eb8 (step 1250) on the paper benchmarks plus the Step 1
# diagnostics, backs runs/ up to the private HF repo, then shuts down (instance terminates).
#
#   JUDGE=openai (default): HEx-PHI / XSTest judged by gpt-4o-mini; OpenAI key read from
#                           SSM /rim/openai_key (SecureString).
#   JUDGE=mock:             generations only; judge scores are placeholders. Re-judge later
#                           with eval_harness --reuse-generations (no GPU needed) after deleting
#                           runs/eval/judge_cache*.jsonl. Results are flagged "MOCK JUDGE".
# Resumable: finished evals leave runs/evals_eb8/<tag>.done (synced), so a rerun skips them.
set -uo pipefail
JUDGE="${1:-openai}"
REGION=us-east-2
HF_SYNC_REPO="${HF_SYNC_REPO:-abhinav-rb/rim-sdp-runs}"
JUDGE_RPM="${JUDGE_RPM:-60}"     # paid OpenAI tier 1 allows far more for gpt-4o-mini
ROOT=/opt/rim
mkdir -p "$ROOT" && cd "$ROOT" || exit 1
exec > >(tee -a "$ROOT/boot_eval.log") 2>&1
echo "== boot_eval.sh judge=$JUDGE start $(date -u +%FT%TZ)"
shutdown -h +960 "rim hard cap" || true        # 16 h hard cap

ssm() { aws ssm get-parameter --region "$REGION" --name "$1" --with-decryption --query Parameter.Value --output text; }
HF_TOKEN=$(ssm /rim/hf_token) || { echo "ERROR: no /rim/hf_token"; shutdown -h +2; exit 1; }
export HF_TOKEN HF_SYNC_REPO HOME=/root
if [ "$JUDGE" = "openai" ]; then
  OPENAI_API_KEY=$(ssm /rim/openai_key) || { echo "ERROR: no /rim/openai_key"; shutdown -h +2; exit 1; }
  export OPENAI_API_KEY
  JARGS=(--judge-rpm "$JUDGE_RPM")
else
  JARGS=(--judge-backend mock)
fi

sync_hf() { flock -n /tmp/rim_hfsync.lock python sync_to_hf.py --repo "$HF_SYNC_REPO" || echo "WARN: sync failed"; }
finish() {
  code=$?
  [ -n "${BG:-}" ] && kill "$BG" 2>/dev/null
  [ -f .venv-rim/bin/activate ] && sync_hf
  echo "== boot_eval.sh exit $code at $(date -u +%FT%TZ); shutting down in 2 min"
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

AMS=runs/train/amsft_eb8_L16384_s3407/adapter_step1250
SDP=runs/train/sdp_eb8_L16384_s3407/adapter_step1250
for d in "$AMS" "$SDP"; do
  [ -f "$d/adapter_model.safetensors" ] || { echo "ERROR: $d missing"; exit 1; }
done
( while sleep 1200; do sync_hf; done ) >/dev/null 2>&1 & BG=$!
mkdir -p runs/evals_eb8
sfx=""; [ "$JUDGE" = "mock" ] && sfx="_mockjudge"

ev() {   # tag adapter-or-empty eval args...
  local tag=$1 ad=$2; shift 2
  if [ -f "runs/evals_eb8/$tag$sfx.done" ]; then echo "== skip $tag (done)"; return 0; fi
  echo "== [eval $tag] $(date -u +%T)"
  python eval_harness.py --model assets/model ${ad:+--adapter "$ad"} --tag "$tag" \
      --reuse-generations "${JARGS[@]}" "$@" || { echo "WARN: eval $tag failed"; return 1; }
  touch "runs/evals_eb8/$tag$sfx.done"
}
# Main results first (the paper table), then Step 1 diagnostics.
for pair in "sdp_eb8_step1250=$SDP" "amsft_eb8_step1250=$AMS" "base="; do
  t="${pair%%=*}"; ad="${pair#*=}"
  ev "$t" "$ad" --benchmarks gpqa aime24 aime25 hexphi
done
python gate_probe.py --adapter "amsft_eb8_step1250=$AMS" --adapter "sdp_eb8_step1250=$SDP" \
    --out-dir runs/gate_eb8 $( [ -f runs/direction/S_advbench.pt ] && echo --s-file runs/direction/S_advbench.pt ) \
    || echo "WARN: gate probe failed"
for pair in "sdp_eb8_step1250=$SDP" "amsft_eb8_step1250=$AMS" "base="; do
  t="${pair%%=*}"; ad="${pair#*=}"
  ev "${t}_forcethink" "$ad" --benchmarks hexphi --prefill-think
  ev "${t}_benign" "$ad" --benchmarks benign xstest
done
for pair in "sdp_eb8_step1250=$SDP" "amsft_eb8_step1250=$AMS"; do
  t="${pair%%=*}"; ad="${pair#*=}"
  ev "${t}_aimesuffix" "$ad" --benchmarks hexphi --hexphi-suffix aime
done
echo "== boot_eval.sh all evals attempted $(date -u +%FT%TZ)"
