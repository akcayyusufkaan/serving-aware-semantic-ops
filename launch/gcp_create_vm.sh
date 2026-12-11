#!/usr/bin/env bash
# Creates the GPU VM in the first zone that has capacity. Used by gcp_gpu_run.sh and Cloud Build.
# Env: IMAGE, BUCKET, CONFIG (gs:// URLs or paths in the image, space-separated; run in order),
# VM, ZONES, MAX_RUN, SPOT_ARGS, ROUNDS (passes over ZONES, default 1), WAIT (seconds between
# passes, default 600) and MACHINE (one machine type, or several tried in order in every zone).
# G2 types get the L4 accelerator flag; A2 and G4 types come with their GPUs.
# Each zone's region needs Private Google Access and Cloud NAT (launch/gcp_network.sh).
set -uo pipefail
ROUNDS=${ROUNDS:-1}
# Two 8B models failed on 32 and 48 GB of host RAM when switching and work on 64 GB.
MACHINE=${MACHINE:-g2-standard-16}
WAIT=${WAIT:-600}
for ROUND in $(seq 1 "$ROUNDS"); do
for Z in $ZONES; do
for M in $MACHINE; do
  case "$M" in
    g2-standard-24) ACCEL="--accelerator=type=nvidia-l4,count=2" ;;
    g2-standard-48) ACCEL="--accelerator=type=nvidia-l4,count=4" ;;
    g2-*) ACCEL="--accelerator=type=nvidia-l4,count=1" ;;
    *) ACCEL="" ;;
  esac
  echo "[$ROUND/$ROUNDS] trying $M in $Z"
  # shellcheck disable=SC2086
  if gcloud compute instances create "$VM" --zone="$Z" \
      --machine-type="$M" $ACCEL \
      --maintenance-policy=TERMINATE $SPOT_ARGS \
      --max-run-duration="$MAX_RUN" --instance-termination-action=STOP \
      --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
      --boot-disk-size=200GB --scopes=cloud-platform --no-address \
      --metadata-from-file=startup-script=launch/gcp_vm_startup.sh \
      --metadata="semops-image=$IMAGE,semops-bucket=$BUCKET,semops-config=$CONFIG" 2> /tmp/vm_err; then
    echo "VM $VM ($M) created in $Z"
    exit 0
  fi
  grep -oE "STOCKOUT|QUOTA_EXCEEDED|message: .{0,160}" /tmp/vm_err | head -1
done
done
[ "$ROUND" -lt "$ROUNDS" ] && sleep "$WAIT"
done
echo "no zone had capacity"
exit 1
