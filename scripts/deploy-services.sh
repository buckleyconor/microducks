#!/usr/bin/env bash
# P4 — deploy the services that sit alongside a station (currently: TensorBoard + its Ingress).
#
# The only interesting part is the image reference. It is substituted from the STATION manifest at
# apply time, because the tag drift that once put the station in ErrImagePull on a tag that had never
# existed was caused by a second copy of that string living in a second file.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null && pwd)"
K="microk8s kubectl"
NS="${NS:-microduck-gym}"
STATION_MANIFEST="${STATION_MANIFEST:-${REPO_DIR}/k8s/station/station-pod.yaml}"
SERVICE_MANIFEST="${SERVICE_MANIFEST:-${REPO_DIR}/k8s/infra/tensorboard.yaml}"

$K get ns "$NS" >/dev/null 2>&1 || { echo "namespace $NS not found — run: make station"; exit 2; }

mapfile -t IMAGES < <(grep -oE 'image: [^ ]*isaaclab-microduck:[^ ]+' "$STATION_MANIFEST" | awk '{print $2}' | sort -u)
if [ "${#IMAGES[@]}" -ne 1 ]; then
  echo "ERROR: expected exactly one isaaclab-microduck image in $STATION_MANIFEST, found ${#IMAGES[@]}" >&2
  printf '    %s\n' "${IMAGES[@]}" >&2
  exit 1
fi
IMAGE="${IMAGES[0]}"
echo "==> services image (from $(basename "$STATION_MANIFEST")): ${IMAGE}"

sed "s|__IMAGE__|${IMAGE}|" "$SERVICE_MANIFEST" | $K apply -f -
$K -n "$NS" rollout status deploy/tensorboard --timeout=300s

NODE_IP="$($K get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')"
PORT="$($K -n ingress get svc traefik -o jsonpath='{.spec.ports[?(@.port==80)].nodePort}' 2>/dev/null)"
echo
echo "  TensorBoard: http://${NODE_IP}:${PORT:-80}/tensorboard/"
echo "  verify:      ./scripts/services-check.sh"
