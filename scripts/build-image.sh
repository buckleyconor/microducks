#!/usr/bin/env bash
# Build the MicroDuck Gym station image and publish it to the local registry.
#
# Prototype decision D1: the *station* runtime is MicroK8s. Docker is used only as
# the image builder; the built image is pushed straight to the in-cluster registry
# (k8s/infra/registry.yaml) so containerd can pull it. No docker-run station path.
#
# Upstream install path honoured here: IsaacLab@exp/microduck docker/Dockerfile.base,
# which layers Isaac Lab (uv workspace, Newton, rsl_rl) onto nvcr.io/nvidia/isaac-sim:6.2.0.
# Verified: that base image pulls anonymously, so no NGC API key is required (decision D3).
set -euo pipefail

# Resolve this repo's absolute path FIRST, before any cd. A later `REPO_DIR=$(cd "$(dirname
# "$0")/.." && pwd)` was computed after the script had already cd'd into the Isaac Lab tree,
# so "./scripts/.." resolved against /srv/microduck/build/IsaacLab -- which also has a
# scripts/ directory, so the cd succeeded silently and the overlay build got the wrong build
# context ("lstat .../IsaacLab/images: no such file or directory"). BASH_SOURCE + resolve
# before cd removes the whole failure class.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null && pwd)"

ISAACLAB_DIR="${ISAACLAB_DIR:-/srv/microduck/build/IsaacLab}"
ISAACLAB_SHA="${ISAACLAB_SHA:-802b8d5daa12b42c48ee205de506a07b08d412c1}"   # exp/microduck, 2026-11-20
ISAACSIM_IMAGE="${ISAACSIM_IMAGE:-nvcr.io/nvidia/isaac-sim}"
ISAACSIM_VERSION="${ISAACSIM_VERSION:-6.2.0}"

# The station manifest is the single source of truth for the image reference.
# Deriving the tag here independently once produced `-802b8d5` while the Pod asked for
# `-802b8d5d`, and the station sat in ErrImagePull on a tag that had never existed.
# Reading it from the manifest makes that class of drift impossible: the station asks for
# exactly what this script builds and pushes.
STATION_MANIFEST="${STATION_MANIFEST:-${REPO_DIR}/k8s/station/station-pod.yaml}"
[ -f "$STATION_MANIFEST" ] || { echo "no station manifest at $STATION_MANIFEST" >&2; exit 1; }
mapfile -t IMAGES < <(grep -oE 'image: [^ ]*isaaclab-microduck:[^ ]+' "$STATION_MANIFEST" | awk '{print $2}' | sort -u)
if [ "${#IMAGES[@]}" -ne 1 ]; then
  echo "ERROR: expected exactly one isaaclab-microduck image in $STATION_MANIFEST, found ${#IMAGES[@]}" >&2
  printf '    %s\n' "${IMAGES[@]}" >&2
  exit 1
fi
IMAGE="${IMAGES[0]}"
REGISTRY="${IMAGE%%/*}"

cd "$ISAACLAB_DIR"

# Fail fast on the pin: an accidental `git pull` on the build tree would otherwise
# silently bake an unpinned branch state into the event image (risk R3).
HEAD_SHA="$(git rev-parse HEAD)"
if [ "$HEAD_SHA" != "$ISAACLAB_SHA" ]; then
  echo "ERROR: $ISAACLAB_DIR is at ${HEAD_SHA}, expected ${ISAACLAB_SHA}" >&2
  echo "Refusing to build. Re-check out the pinned SHA or override ISAACLAB_SHA." >&2
  exit 1
fi

echo "==> base   : ${ISAACSIM_IMAGE}:${ISAACSIM_VERSION}"
echo "==> source : ${ISAACLAB_DIR} @ ${HEAD_SHA}"
echo "==> image  : ${IMAGE}  (read from $(basename "$STATION_MANIFEST"))"
echo "==> repo   : ${REPO_DIR}"

# Extra packages the upstream image deliberately omits but the lab needs:
#   video -> moviepy, required by `isaaclab play --video ...` (video_recorders import it)
# Read upstream's own IMAGE_EXTRAS default instead of restating it, so a future upstream
# change to that list is inherited rather than silently overridden.
UPSTREAM_EXTRAS=$(grep -oP '(?<=ARG IMAGE_EXTRAS=")[^"]+' docker/Dockerfile.base | head -1)
[ -n "$UPSTREAM_EXTRAS" ] || { echo "ERROR: could not read IMAGE_EXTRAS default from docker/Dockerfile.base" >&2; exit 1; }
IMAGE_EXTRAS="${UPSTREAM_EXTRAS} --extra video"
echo "==> extras :${IMAGE_EXTRAS}"

# Stage 1 tag is an intermediate; only ${IMAGE} is published.
STAGE1="${IMAGE}-stage1"

# Stage 1 builds from the Isaac Lab tree (that's the upstream Dockerfile's context).
docker buildx build \
  --progress=plain \
  -f docker/Dockerfile.base \
  --build-arg "ISAACSIM_BASE_IMAGE_ARG=${ISAACSIM_IMAGE}" \
  --build-arg "ISAACSIM_VERSION_ARG=${ISAACSIM_VERSION}" \
  --build-arg "IMAGE_EXTRAS=${IMAGE_EXTRAS}" \
  -t "${STAGE1}" \
  .

# Stage 2 builds from OUR repo (different context: images/Dockerfile.station lives here,
# not in the Isaac Lab tree -- building it from the Isaac Lab context fails with
# "lstat images: no such file or directory").
docker buildx build \
  --progress=plain \
  -f "${REPO_DIR}/images/Dockerfile.station" \
  --build-arg "BASE_IMAGE=${STAGE1}" \
  -t "${IMAGE}" \
  --push \
  "${REPO_DIR}"

echo "==> pushed ${IMAGE}"
REPO="${IMAGE#*/}"; REPO="${REPO%%:*}"
curl -sf "http://${REGISTRY}/v2/${REPO}/tags/list" \
  | jq -r '.tags[]' | sed 's/^/    tag: /'
