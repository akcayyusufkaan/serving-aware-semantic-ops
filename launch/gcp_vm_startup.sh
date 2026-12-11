#!/usr/bin/env bash
# GCE startup script. Settings come from instance metadata:
#   semops-image     image to run (Artifact Registry)
#   semops-bucket    GCS bucket name for data/ and results/
#   semops-config    config paths inside the image or gs:// URLs, space-separated and run in order
#                    on this VM (default: configs/cuad.yaml)
#   semops-on-finish delete (default) | stop | none: what the VM does after uploading results
# Uses the GPU when one is present. Startup scripts run on every boot, so a restarted
# spot VM pulls earlier results back and the runner skips finished runs.
set -uo pipefail

md() { curl -sf -H "Metadata-Flavor: Google" \
  "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }

IMAGE=$(md semops-image)
BUCKET=$(md semops-bucket)
CONFIG=$(md semops-config || echo configs/cuad.yaml)
ON_FINISH=$(md semops-on-finish || echo delete)
WORK=${SEMOPS_WORK:-/opt/semops}
RESULTS="gs://${BUCKET}/results"

mkdir -p "$WORK/hf-cache" "$WORK/results" "$WORK/data"
STAMP=$(date +%Y%m%dT%H%M%S)
SETUP_LOG="$WORK/results/vm_${STAMP}_setup.log"

# apt is often locked by unattended upgrades right after boot: wait for the lock and retry.
APT=(apt-get -q -o DPkg::Lock::Timeout=600)
apt_install() {
  for _ in 1 2 3; do
    "${APT[@]}" update && "${APT[@]}" install -y "$@" && return 0
    sleep 30
  done
  return 1
}

if ! command -v docker > /dev/null; then
  apt_install docker.io >> "$SETUP_LOG" 2>&1 || echo "docker install failed" >> "$SETUP_LOG"
fi
gcloud auth configure-docker "${IMAGE%%/*}" --quiet
docker pull "$IMAGE"

gcloud storage rsync -r "$RESULTS" "$WORK/results" 2> /dev/null || true
gcloud storage rsync -r "gs://${BUCKET}/data" "$WORK/data" 2> /dev/null || true

# Configs in GCS override the ones baked into the image, so config changes need no rebuild.
CONFIG_MOUNT=()
RUN_CONFIGS=()
I=0
for C in $CONFIG; do
  if [[ "$C" == gs://* ]]; then
    I=$((I + 1))
    gcloud storage cp "$C" "$WORK/run_config_$I.yaml"
    CONFIG_MOUNT+=(-v "$WORK/run_config_$I.yaml:/app/run_config_$I.yaml:ro")
    C=/app/run_config_$I.yaml
  fi
  RUN_CONFIGS+=("$C")
done
MACHINE_TYPE=$(curl -sf -H "Metadata-Flavor: Google" \
  http://metadata.google.internal/computeMetadata/v1/instance/machine-type | awk -F/ '{print $NF}')
export MACHINE_TYPE

HF_TOKEN=$(gcloud secrets versions access latest --secret=hf-token 2> /dev/null || true)
export HF_TOKEN

GPU_ARGS=()
if lspci | grep -qi nvidia; then
  # Deep Learning VM images ship the driver; wait until it is loaded.
  for _ in $(seq 1 60); do nvidia-smi > /dev/null 2>&1 && break; sleep 10; done
  nvidia-smi
  if ! docker info 2> /dev/null | grep -qi nvidia; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
      gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt_install nvidia-container-toolkit >> "$SETUP_LOG" 2>&1 || echo "nvidia-container-toolkit install failed" >> "$SETUP_LOG"
    nvidia-ctk runtime configure --runtime=docker && systemctl restart docker
  fi
  GPU_ARGS=(--gpus all)
fi

LOG="$WORK/results/vm_${STAMP}.log"
# Host memory every 5 s (used MiB), to see peaks around model switches.
( while true; do echo "$(date +%T) $(free -m | awk '/Mem:/{print $3}')"; sleep 5; done ) > "${LOG%.log}_mem.log" &
MEM_PID=$!
# Results every 10 minutes, so a run stopped by MAX_RUN still leaves what it finished in GCS.
( while sleep 600; do gcloud storage rsync -r "$WORK/results" "$RESULTS" > /dev/null 2>&1; done ) &
SYNC_PID=$!
STATUS=0
for C in "${RUN_CONFIGS[@]}"; do
  echo "== config $C on $MACHINE_TYPE" | tee -a "$LOG"
  docker run --rm "${GPU_ARGS[@]}" --ipc=host \
    -v "$WORK/hf-cache:/models" \
    -v "$WORK/results:/results" \
    -v "$WORK/data:/data:ro" \
    "${CONFIG_MOUNT[@]}" \
    -e HF_TOKEN -e RUN_ENV=gcp -e IMAGE_DIGEST="$IMAGE" -e MACHINE_TYPE \
    "$IMAGE" --config "$C" 2>&1 | tee -a "$LOG"
  S=${PIPESTATUS[0]}
  echo "harness exited with status $S for $C" | tee -a "$LOG"
  [ "$S" -ne 0 ] && STATUS=$S
  gcloud storage rsync -r "$WORK/results" "$RESULTS" > /dev/null 2>&1
done

kill "$MEM_PID" "$SYNC_PID" 2> /dev/null
# Kernel messages (e.g. the OOM killer) and memory state, for diagnosing failed runs.
{ date; free -m; nvidia-smi; dmesg | tail -300; } > "${LOG%.log}_system.log" 2>&1

gcloud storage rsync -r "$WORK/results" "$RESULTS"
# Picked up by the e-mail alert, if one is set up.
gcloud logging write semops "run finished: config=$CONFIG status=$STATUS results=$RESULTS" --severity=NOTICE || true

NAME=$(curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name)
ZONE=$(curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')
case "$ON_FINISH" in
  delete) gcloud compute instances delete "$NAME" --zone="$ZONE" --quiet || shutdown -h now ;;
  stop) shutdown -h now ;;
esac
