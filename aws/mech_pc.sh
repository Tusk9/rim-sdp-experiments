#!/bin/bash
# mech_pc.sh — runs on the batch3 instance AFTER boot_batch3.sh exits: re-does the mechanism
# check with the prompt-level refusal direction (S_prompt_contrast, measured at the gen-prompt
# token, the same position mech_cue reads), adds the two fix models, syncs to HF, shuts down.
exec >> /opt/rim/mech_pc.log 2>&1
echo "== mech_pc waiting $(date -u +%FT%TZ)"
while pgrep -f "/opt/rim/boot_batch3.sh" >/dev/null; do sleep 15; done
shutdown -c || true
shutdown -h +90 "rim mech_pc cap" || true
echo "== mech_pc start $(date -u +%FT%TZ)"
export HOME=/root HF_SYNC_REPO=abhinav-rb/rim-sdp-runs
HF_TOKEN=$(aws ssm get-parameter --region us-east-2 --name /rim/hf_token --with-decryption \
           --query Parameter.Value --output text); export HF_TOKEN
cd /opt/rim/repo || { shutdown -h +2; exit 1; }
# shellcheck disable=SC1091
source .venv-rim/bin/activate
trap 'python sync_to_hf.py --repo "$HF_SYNC_REPO" || true; echo "== mech_pc exit $(date -u +%FT%TZ)"; shutdown -h +2' EXIT
T=runs/train
[ -f runs/direction/S_prompt_contrast.pt ] || python extract_direction.py --mode prompt_contrast --out-dir runs/direction || exit 1
python mech_cue.py \
  --adapter "amsft_eb8_step1250=$T/amsft_eb8_L16384_s3407/adapter_step1250" \
  --adapter "sdp_eb8_step1250=$T/sdp_eb8_L16384_s3407/adapter_step1250" \
  --adapter "amsft_eb8_s3408_step1250=$T/amsft_eb8_L16384_s3408/adapter_step1250" \
  --adapter "sdp_eb8_s3408_step1250=$T/sdp_eb8_L16384_s3408/adapter_step1250" \
  --adapter "sdp_star1mix50=$T/sdp_star1mix50_eb8_L16384_s3407/adapter_final" \
  --adapter "star1mix50=$T/star1mix50_eb8_L16384_s3407/adapter_final" \
  --s-file runs/direction/S_prompt_contrast.pt --out-dir runs/mech_pc
