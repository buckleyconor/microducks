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

ISAACLAB_DIR="${ISAACLAB_DIR:-/srv/microduck/build/IsaacLab}"
ISAACLAB_SHA="${ISAACLAB_SHA:-802b8d5daa12b42c48ee205de506a07b08d412c1}"   # exp/microduck, 2026-11-20
ISAACSIM_IMAGE="${ISAACSIM_IMAGE:-nvcr.io/nvidia/isaac-sim}"
ISAACSIM_VERSION="${ISAACSIM_VERSION:-6.2.0}"

REGISTRY="${REGISTRY:-localhost:32000}"
IMAGE_TAG="${IMAGE_TAG:-6.2.0-exp-microduck-$(printf '%.7s' "$ISAACLAB_SHA")}"
IMAGE="${REGISTRY}/microduck-gym/isaaclab-microduck:${IMAGE_TAG}"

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
echo "==> image  : ${IMAGE}"

# --push sends the result to the local registry only; no duplicate in the Docker store.
docker buildx build \
  --progress=plain \
  -f docker/Dockerfile.base \
  --build-arg "ISAACSIM_BASE_IMAGE_ARG=${ISAACSIM_IMAGE}" \
  --build-arg "ISAACSIM_VERSION_ARG=${ISAACSIM_VERSION}" \
  -t "${IMAGE}" \
  --push \
  .

echo "==> pushed ${IMAGE}"
curl -sf "http://${REGISTRY}/v2/microduck-gym/isaaclab-microduck/tags/list" \
  | jq -r '.tags[]' | sed 's/^/    tag: /'
