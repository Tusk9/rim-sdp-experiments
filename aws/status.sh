#!/usr/bin/env bash
# status.sh JOB — last log lines from the training instance (runs on the Mac).
set -euo pipefail
JOB="${1:-amsft_eb8}"
export AWS_PROFILE=rim AWS_REGION=us-east-2
cd "$(dirname "$0")"
IID=$(cat ".instance_$JOB")
aws ec2 describe-instances --instance-ids "$IID" --query 'Reservations[0].Instances[0].[State.Name,LaunchTime]' --output text
CID=$(aws ssm send-command --instance-ids "$IID" --document-name AWS-RunShellScript \
  --parameters "commands=[\"grep -v -i 'token' /opt/rim/boot_$JOB.log | tail -${2:-8}; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader\"]" \
  --query Command.CommandId --output text)
sleep 4
aws ssm get-command-invocation --command-id "$CID" --instance-id "$IID" --query StandardOutputContent --output text
