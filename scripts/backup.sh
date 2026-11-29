#!/usr/bin/env bash
# Refresh the shutdown-safe backup set in /srv/microduck/backup.
#
# Every artefact is *verified* after writing, because a backup that fails silently is worse than
# no backup: you trust it and then discover it is empty at the worst possible moment.
#
# NOTE: this writes to the SAME virtual disk as the work. Safe across a power-off. If the VM is
# going to be recreated/re-provisioned, copy the directory off-box afterwards:
#   scp -r demouser@$(hostname -I | awk '{print $1}'):/srv/microduck/backup ~/Downloads/
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." >/dev/null && pwd)"
BK="${BACKUP_DIR:-/srv/microduck/backup}"
ISAACLAB_DIR="${ISAACLAB_DIR:-/srv/microduck/build/IsaacLab}"
NS="${NS:-microduck-gym}"
REG_NS="${REG_NS:-container-registry}"
K="${K:-microk8s kubectl}"

mkdir -p "$BK"
cd "$REPO_DIR"
SHA="$(git rev-parse --short HEAD)"
echo "== backing up repo at $SHA into $BK"

echo "-- git bundle (full history)"
git bundle create "$BK/repo-$SHA.bundle" --all >/dev/null 2>&1
git bundle verify "$BK/repo-$SHA.bundle" >/dev/null 2>&1 && echo "   bundle verifies" \
  || { echo "   ERROR: bundle does not verify" >&2; exit 1; }
git rev-parse HEAD > "$BK/HEAD.txt"
# keep only the newest two bundles so repeated runs do not accumulate
ls -1t "$BK"/repo-*.bundle 2>/dev/null | tail -n +3 | xargs -r rm -f

echo "-- pinned Isaac Lab checkout (so a rebuild never depends on GitHub)"
if [ -d "$ISAACLAB_DIR/.git" ]; then
  tar --exclude='.git/lfs' -C "$(dirname "$ISAACLAB_DIR")" \
      -czf "$BK/IsaacLab-exp-microduck-802b8d5d.tar.gz" "$(basename "$ISAACLAB_DIR")"
  test "$(tar -tzf "$BK/IsaacLab-exp-microduck-802b8d5d.tar.gz" | wc -l)" -gt 1000 \
    && echo "   checkout archived" || { echo "   ERROR: checkout archive too small" >&2; exit 1; }
else
  echo "   skipped: $ISAACLAB_DIR not present"
fi

echo "-- station volume essentials (props, walker checkpoint, lab data)"
PVC=$(ls -d /var/snap/microk8s/common/default-storage/${NS}-station-data-pvc-* 2>/dev/null | head -1 || true)
if [ -n "${PVC:-}" ]; then
  # archive only the subdirs that exist, so a fresh cluster does not fail the backup
  #
  # isaaclab-logs is the rsl_rl run history (/workspace/isaaclab/logs -> PVC subPath isaaclab-logs) and it
  # was NOT in this list, which quietly hollowed out two promises: "a score challenged at 8pm can be re-run
  # at 9pm" and the house policy's provenance. Frozen policies are *copies*, so the run dir is the only
  # TensorBoard-event record of how each one was trained, and results.csv rows name run dirs by path. It
  # survives a pod restart; it did not survive a lost PVC. Compression is not the reason to skip it:
  # measured, model_*.pt gzip to 92.2% (weights do not compress) while events.out.tfevents.* go to 23.8%,
  # so the archive costs ~1.5 GB and some CPU for a 7% ratio -- the events are where gzip earns anything.
  SUBDIRS=()
  for d in assets-simready pretrained-checkpoints lab isaaclab-logs; do
    [ -d "$PVC/$d" ] && SUBDIRS+=("$d")
  done
  if [ "${#SUBDIRS[@]}" -gt 0 ]; then
    sudo tar -czf "$BK/station-pvc-essential.tar.gz" -C "$PVC" "${SUBDIRS[@]}"
    # Verify with a shell match, not `grep -q` in a pipeline: grep -q exits on first match,
    # tar then dies of SIGPIPE, and `set -o pipefail` turns a perfectly good archive into a
    # false "archive is empty" failure. Verified the hard way.
    listing=$(sudo tar -tzf "$BK/station-pvc-essential.tar.gz")
    n=$(printf '%s\n' "$listing" | wc -l)
    if [[ "$listing" == *"assets-simready/"* || "$listing" == *"pretrained-checkpoints/"* ]]; then
      echo "   $n files archived (${SUBDIRS[*]})"
    else
      echo "   ERROR: PVC archive has no props or checkpoints" >&2; exit 1
    fi
  else
    echo "   skipped: no station data subdirectories under $PVC"
  fi
else
  echo "   skipped: station PVC directory not found"
fi

echo "-- live cluster state + environment facts"
{ echo "# live state captured $(date -u +%FT%TZ) (repo $SHA)"
  for ns in "$NS" "$REG_NS"; do
    echo; echo "## namespace $ns"
    $K get deploy,pod,svc,pvc,cm -n "$ns" -o yaml 2>/dev/null || true
  done
  echo; echo "## node allocatable"; $K get node -o jsonpath='{.items[0].status.allocatable}'; echo
  echo; echo "## images in local registry"
  curl -sf http://localhost:32000/v2/_catalog 2>/dev/null || echo "(registry not reachable)"
  echo; echo "## microk8s addons"; microk8s status 2>/dev/null | sed -n '/addons:/,$p' || true
} > "$BK/cluster-state.yaml"

nvidia-smi -q > "$BK/nvidia-smi-q.txt" 2>&1 || true
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,compute_cap --format=csv \
  > "$BK/nvidia-smi-summary.csv" 2>&1 || true
# The two facts the blocker hinges on, captured on their own so a diff after the hardware change
# is obvious at a glance.
{ nvidia-smi -q 2>/dev/null | grep -iE "Product Name|Product Brand|Virtualization Mode|vGPU Software" -A1
  echo "--- cudaMallocAsync supported? (see make mempool for the full probe) ---"
  dpkg -l 2>/dev/null | grep -iE "grid|nvidia-linux" | head -5
} > "$BK/gpu-provisioning.txt" 2>&1 || true
dpkg -l 2>/dev/null | grep -iE "nvidia" > "$BK/nvidia-packages.txt" || true
microk8s version > "$BK/microk8s-version.txt" 2>&1 || true
docker info > "$BK/docker-info.txt" 2>&1 || true
cp /etc/docker/daemon.json "$BK/docker-daemon.json" 2>/dev/null || true

echo "-- making the set readable so it can be copied off-box without sudo"
sudo chown -R "$(id -un):$(id -gn)" "$BK"

echo
echo "== backup set:"
ls -la "$BK" | awk 'NR>1 && $5>0 {printf "   %8.1f MB  %s\n", $5/1048576, $9}' | sort -k1 -rn | head -12
echo "   total: $(du -sh "$BK" | cut -f1)"
echo
echo "   Reminder: this is the SAME disk as the work. If the VM is being recreated, run:"
echo "     scp -r $BK demouser@$(hostname -I | awk '{print $1}'):~/microduck-gym-backup/"
