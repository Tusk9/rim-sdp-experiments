# AWS runner (no SSH)

These scripts launch one GPU instance from a laptop, run a boot script on it through SSM, back up `runs/` to a private HF repo every 20 min, and terminate the instance when the job ends. They produced the runs in `BATCH8_RESULTS.md`.

## One-time setup (us-east-2)

- An IAM role `rim-ssm-role` with `AmazonSSMManagedInstanceCore` and `ssm:GetParameter` on `/rim/hf_token`.
- `/rim/hf_token` stored as a SecureString parameter (an HF write token).
- A GPU quota ("Running On-Demand G and VT instances") of at least 4 vCPUs.
- A local AWS CLI profile `rim`.

## Use

| Script | What it does |
|---|---|
| `launch_train.sh JOB SCRIPT ARG` | Launch `${ITYPE:-g6e.xlarge}` (Deep Learning base AMI, 250 GB, shutdown = terminate). Try each zone, wait for SSM, then start `SCRIPT ARG` detached. |
| `retry_launch.sh JOB SCRIPT ARG` | Retry every 15 min for up to 12 h, trying g6e, then g5, then g6 (all xlarge, 4 vCPU). |
| `status.sh JOB [N]` | Instance state, the last N log lines and GPU memory. |
| `boot_train.sh amsft_eb8\|sdp_eb8` | Train one batch-8 run. |
| `boot_eval.sh openai\|mock` | Main evals for base / AM-SFT / SDP. |
| `boot_batch2.sh` | Everyday cues and seed 3408 (train + eval). |
| `boot_batch3.sh go` | Base cue control, `mech_cue.py`, the SDP + STAR-1 and AM-SFT + STAR-1 fix runs, and their evals and gate probe. |
| `mech_pc.sh` | After batch 3: S_prompt_contrast and `mech_cue.py` for all models. |

Every boot script has a hard-cap `shutdown`, plus a trap that syncs `runs/` to HF and shuts down on exit. GPU evals use `--judge-backend mock`; judging happens on the laptop (see `BATCH8_RESULTS.md`, Reproduce).

The default HF repo is `abhinav-rb/rim-sdp-runs`. Override it with `HF_SYNC_REPO`.
