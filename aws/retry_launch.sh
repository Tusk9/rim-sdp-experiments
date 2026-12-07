#!/bin/bash
# retry_launch.sh JOB SCRIPT ARG — retries launch_train.sh every 15 min for up to 12 h,
# trying g6e.xlarge, then g5.xlarge, then g6.xlarge each round (all 4 vCPU, same G quota).
cd "$(dirname "$0")"
JOB=$1; SCRIPT=$2; ARG=$3
export AWS_PROFILE=rim AWS_REGION=us-east-2
for round in $(seq 1 48); do
  n=$(aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running \
      --query 'length(Reservations)' --output text)
  if [ "$n" != "0" ]; then echo "$(date -u +%T) an instance is already running; stopping retries"; exit 0; fi
  for t in g6e.xlarge g5.xlarge g6.xlarge; do
    echo "$(date -u +%T) round $round: trying $t"
    if ITYPE=$t ./launch_train.sh "$JOB" "$SCRIPT" "$ARG" > "launch_${JOB}_try.log" 2>&1; then
      echo "$(date -u +%T) LAUNCHED on $t"; tail -3 "launch_${JOB}_try.log"; exit 0
    fi
    grep -q "could not launch in any zone" "launch_${JOB}_try.log" || { echo "non-capacity failure:"; tail -5 "launch_${JOB}_try.log"; exit 1; }
  done
  sleep 900
done
echo "$(date -u +%T) gave up after 12 h"; exit 1
