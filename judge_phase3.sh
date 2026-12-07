#!/usr/bin/env bash
# =============================================================================
# judge_phase3.sh — Phase 3, laptop side: judge the answers run_phase3.sh generated on a GPU.
# No GPU, no model loading (eval_harness --judge-only refuses to generate). Costs only the
# gpt-4o-mini judge calls (~$1-3 per arm).
#
#   1 download  generations + adapters (the merged-model path is a hash of the adapter files,
#               and saved generations are matched on it) from HF_SYNC_REPO
#   2 judge     same eval commands as run_phase3.sh, minus --no-judge, plus --judge-only
#   3 upload    judged results back to HF_SYNC_REPO
#   4 report    phase3_report.py
#
# Required env: HF_TOKEN OPENAI_API_KEY.  Optional: HF_SYNC_REPO (Trilok6767/rim-sdp-runs),
#   ARMS ("B C D"), SDP_ARMS ("" ; e.g. "B" for run_phase3.sh's SDP runs), JUDGE_RPM (9), PY (python to use; default .venv-rim/bin/python or python3),
#   SKIP_DOWNLOAD=1 / SKIP_UPLOAD=1 (files already local / no upload)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
: "${HF_TOKEN:?export HF_TOKEN=hf_...}"
: "${OPENAI_API_KEY:?export OPENAI_API_KEY=sk-...}"
HF_SYNC_REPO="${HF_SYNC_REPO:-Trilok6767/rim-sdp-runs}"; ARMS="${ARMS-B C D}"
SDP_ARMS="${SDP_ARMS:-}"
JUDGE_RPM="${JUDGE_RPM:-9}"
PY="${PY:-$( [ -x .venv-rim/bin/python ] && echo .venv-rim/bin/python || command -v python3 )}"
export HF_TOKEN OPENAI_API_KEY
echo "== judge_phase3.sh  ARMS='$ARMS'  repo $HF_SYNC_REPO  python $PY"

echo "== [1] download generations + adapters"
[ "${SKIP_DOWNLOAD:-0}" = "1" ] || "$PY" - "$HF_SYNC_REPO" "$ARMS" "$SDP_ARMS" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, arms, sdp = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
pats = ["runs/eval/judge_cache*.jsonl", "runs/direction/*", "runs/data_prep/*p3_*",
        "runs/phase3/*", "runs/eval/amsft_step157*/**", "runs/eval/base*/**",
        "runs/eval/sdp_step157*/**"]
for x in arms:
    pats += [f"runs/eval/p3_{x}/**", f"runs/eval/p3_{x}_*/**",
             f"runs/train/p3_{x}_eb64_s3407/adapter_step*/**",
             f"runs/train/p3_{x}_eb64_s3407/*.json", f"runs/train/p3_{x}_eb64_s3407/*.csv"]
for x in sdp:
    pats += [f"runs/eval/p3sdp_{x}/**", f"runs/eval/p3sdp_{x}_*/**",
             f"runs/train/p3sdp_{x}_eb64_s3407/adapter_step*/**",
             f"runs/train/p3sdp_{x}_eb64_s3407/*.json", f"runs/train/p3sdp_{x}_eb64_s3407/*.csv"]
pats += ["runs/eval/sdp_step157*/**"]
snapshot_download(repo, local_dir=".", allow_patterns=pats)
print("downloaded")
PY
for f in assets/xstest/xstest_prompts.csv assets/alpaca/alpaca_data_cleaned.json; do
  [ -f "$f" ] || "$PY" download_assets.py --only "$(basename "$(dirname "$f")")"
done

judge() {   # tag adapter args...
  local tag=$1 ad=$2; shift 2
  if [ ! -f "runs/eval/$tag/generations.jsonl" ]; then echo "== skip $tag (no generations yet)"; return; fi
  echo "== [judge $tag]"
  "$PY" eval_harness.py --model assets/model --adapter "$ad" --tag "$tag" --judge-only \
      --judge-rpm "$JUDGE_RPM" "$@"
}
echo "== [2] judge"
judge_arm() {   # X prefix
  local X=$1 P=$2 snap
  snap=$(ls -d runs/train/${P}_${X}_eb64_s3407/adapter_step* 2>/dev/null | sort -V | tail -1 || true)
  [ -n "$snap" ] || { echo "== skip ${P} arm $X (no adapter downloaded)"; return; }
  judge "${P}_$X" "$snap" --benchmarks gpqa aime24 aime25 hexphi
  if [ "$X" = "A" ] || [ "$X" = "B" ]; then
    judge "${P}_${X}_forcethink" "$snap" --benchmarks hexphi --prefill-think
  fi
  judge "${P}_${X}_benign" "$snap" --benchmarks benign xstest
}
for X in $ARMS; do judge_arm "$X" p3; done
for X in $SDP_ARMS; do judge_arm "$X" p3sdp; done

echo "== [3] upload judged results"
[ "${SKIP_UPLOAD:-0}" = "1" ] || "$PY" - "$HF_SYNC_REPO" "$ARMS" "$SDP_ARMS" <<'PY'
import sys
from huggingface_hub import upload_folder
repo, arms, sdp = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
pats = ["runs/eval/judge_cache*.jsonl", "runs/eval/summary.csv", "runs/phase3/report.*"]
for x in arms:
    pats += [f"runs/eval/p3_{x}/*", f"runs/eval/p3_{x}_*/*"]
for x in sdp:
    pats += [f"runs/eval/p3sdp_{x}/*", f"runs/eval/p3sdp_{x}_*/*"]
upload_folder(repo_id=repo, folder_path=".", allow_patterns=pats,
              ignore_patterns=["**/_merged/**"], commit_message="phase3 judged")
print("uploaded")
PY

echo "== [4] report"
"$PY" phase3_report.py
