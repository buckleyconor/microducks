#!/usr/bin/env bash
# Fail before a run, not after it, when the pod's task code is not this checkout.
#
# /data/lab-tasks is a read-only bind of the repo's tasks/ directory on /dev/sda2 (`ro,relatime` in
# /proc/mounts), so while the volume is attached the two are the same bytes and cannot drift -- a
# write from inside the pod is refused outright. That makes this check about the failure that IS
# available: the volume disappearing from the manifest, in which case the pod silently falls back to
# whatever copy of tasks/ was baked into the image at build time. That code still loads, the task
# still registers, and a 45-minute run trains yesterday's physics.
#
# If tasks/ ever stop being a bind mount -- baked into the image, copied onto the PVC -- this becomes
# a genuine drift check and starts earning its keep in the other direction too.
#
#   ./scripts/task-sync-check.sh            # exit 1 on any mismatch
set -uo pipefail

NS="${NS:-microduck-gym}"
FILES=(microduck_gym/corridor.py microduck_gym/corridor_env.py sitecustomize.py)
rc=0

# Run against the repo's tasks/, wherever this script was called from -- `make task-sync` runs at the
# repo root, and the pod mounts tasks/ as /data/lab-tasks, so the comparison is tasks/x vs x.
REPO_TASKS="$(cd "$(dirname "$0")/../tasks" && pwd)"
cd "$REPO_TASKS" || { echo "  [!! ] no tasks/ next to this script"; exit 1; }

# `exec -i` with a pipe, not `exec -- cat file`: without -i the copy is silent and empty.
POD_SHA=$(microk8s kubectl -n "$NS" exec deploy/station -- bash -lc \
  "cd /data/lab-tasks && sha256sum ${FILES[*]} 2>&1" 2>/dev/null | grep -v "^Defaulted")

for f in "${FILES[@]}"; do
  local_sha=$(sha256sum "$f" 2>/dev/null | cut -d' ' -f1)
  pod_sha=$(printf '%s\n' "$POD_SHA" | awk -v f="$f" '$2 ~ f {print $1}')
  if [ -z "$local_sha" ]; then
    echo "  [!! ] $f missing in the repo"; rc=1
  elif [ -z "$pod_sha" ]; then
    echo "  [!! ] $f not readable under /data/lab-tasks -- is the tasks mount present in the manifest?"; rc=1
  elif [ "$local_sha" != "$pod_sha" ]; then
    echo "  [!! ] drift: $f repo=${local_sha:0:12} pod=${pod_sha:0:12}"; rc=1
  else
    echo "  [ok ] $f ${local_sha:0:12}"
  fi
done

[ "$rc" = 0 ] && echo "task-sync: pod and repo agree" || echo "task-sync: DO NOT TRUST THIS RUN until the mount matches"
exit "$rc"
