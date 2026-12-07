#!/usr/bin/env bash
# launch_train.sh JOB [SCRIPT] [ARG] — runs on the Mac. Launches one g6e.xlarge, starts boot_train.sh on it
# through SSM (detached), and prints the instance id. Check progress with:
#   aws ssm send-command ... "tail -5 /opt/rim/boot_JOB.log"   (see status.sh)
set -euo pipefail
JOB="${1:-amsft_eb8}"
SCRIPT="${2:-boot_train.sh}"   # e.g. boot_eval.sh
ARG="${3:-$JOB}"              # argument passed to the script (job name, or openai|mock)
export AWS_PROFILE=rim AWS_REGION=us-east-2
cd "$(dirname "$0")"
aws ssm get-parameter --name /rim/hf_token --query Parameter.Name --output text >/dev/null \
  || { echo "ERROR: /rim/hf_token not set (see setup step)"; exit 1; }
AMI=$(aws ssm get-parameter --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
      --query Parameter.Value --output text)
IID=""
# Try each availability zone's default subnet in turn (g6e capacity varies by zone).
for SUB in $(aws ec2 describe-subnets --filters Name=default-for-az,Values=true \
             --query 'Subnets[].SubnetId' --output text); do
  IID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "${ITYPE:-g6e.xlarge}" --subnet-id "$SUB" \
        --iam-instance-profile Name=rim-ssm-role --instance-initiated-shutdown-behavior terminate \
        --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=250,VolumeType=gp3,DeleteOnTermination=true}' \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=rim-$JOB}]" \
        --query 'Instances[0].InstanceId' --output text 2>/tmp/rim_launch_err) && break
  echo "no capacity in $SUB ($(grep -o 'InsufficientInstanceCapacity' /tmp/rim_launch_err | head -1)); trying next zone"
  IID=""
done
[ -n "$IID" ] || { echo "ERROR: could not launch in any zone"; cat /tmp/rim_launch_err; exit 1; }
echo "$IID" > ".instance_$JOB"
echo "launched $IID ($JOB); waiting for SSM..."
aws ec2 wait instance-running --instance-ids "$IID"
for _ in $(seq 1 60); do
  s=$(aws ssm describe-instance-information --filters "Key=InstanceIds,Values=$IID" \
      --query 'InstanceInformationList[0].PingStatus' --output text)
  [ "$s" = "Online" ] && break; sleep 10
done
[ "$s" = "Online" ] || { echo "ERROR: SSM never came online; terminating"; aws ec2 terminate-instances --instance-ids "$IID" >/dev/null; exit 1; }
B64=$(base64 < "$SCRIPT" | tr -d '\n')
aws ssm send-command --instance-ids "$IID" --document-name AWS-RunShellScript \
  --parameters "commands=[\"mkdir -p /opt/rim && echo $B64 | base64 -d > /opt/rim/$SCRIPT && chmod +x /opt/rim/$SCRIPT && setsid nohup /opt/rim/$SCRIPT $ARG >/dev/null 2>&1 < /dev/null &\"]" \
  --query Command.CommandId --output text >/dev/null
echo "started $SCRIPT $ARG on $IID"
