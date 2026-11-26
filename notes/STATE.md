# STATE — resume playbook (written before the VM shutdown for the GPU change)

Last updated: prototype at commit `c42b8fc` (clean tree), station Running, **15 PASS / 0 FAIL**, lab physics
**blocked** by CUDA memory pools being unavailable (`notes/BLOCKER-vgpu-mempool.md`).

---

## 1. Do this first after the VM is back (~2 min, tells you if the change worked)

```bash
sudo microk8s start                      # if it did not autostart
microk8s kubectl wait --for=condition=Ready pods --all-namespaces --all --timeout=600s
cd ~/projects/microduck-gym
./scripts/check-mempool.sh               # GO / NO-GO in ~60 s, uses the lab's own torch+warp
```

* **GO** → continue: `make check && make station && ./scripts/station-check.sh`, then resume **P1**
  (`fetch-walker.sh` → play smoke → video) and **P3** (`make calibrate`).
* **NO-GO** → stop. Do not debug Isaac Sim; the physics engine cannot start. Re-check provisioning
  with `nvidia-smi -q | grep -iE "Product Brand|Virtualization Mode|vGPU" -A1` and fall back to
  options B/C in the blocker note.

Also worth capturing after the change, to compare with the pre-change facts in
`/srv/microduck/backup/nvidia-smi-q.txt`:

```bash
nvidia-smi -q > /srv/microduck/backup/nvidia-smi-q-AFTER.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee /srv/microduck/backup/nvidia-smi-summary-AFTER.csv
```

## 2. What is deployed / where things live

| Thing | Location |
|---|---|
| Repo (git, 4 commits) | `~/projects/microduck-gym` — scripts, manifests, spec, notes |
| Image | `localhost:32000/microduck-gym/isaaclab-microduck:6.2.0-exp-microduck-802b8d5d-r2` (in local registry; `-stage1` and two stale `-802b8d5*` tags also present) |
| Registry | Deployment `container-registry/registry`, registry:2.8.3, NodePort **32000**, 150Gi PVC |
| Station | Deployment `microduck-gym/station` (Recreate), PVC `station-data` 200Gi |
| Build tree | `/srv/microduck/build/IsaacLab` @ pinned `802b8d5d` (enforced by the build script) |
| Station data | PVC hostPath `/var/snap/microk8s/common/default-storage/microduck-gym-station-data-pvc-*` (props 337M, walker 4.7M, compute-cache 170M) |
| Backups | `/srv/microduck/backup/` (399 MB) — **on this same disk, see §5** |

Pins that must not drift: Isaac Lab `exp/microduck` @ `802b8d5daa12b42c48ee205de506a07b08d412c1`,
Isaac Sim `6.2.0`, SimReady revision `9d4556bfe80868c1d27a7a7ba1c2774e63e8cedd`, task
`IsaacContrib-Velocity-Rough-MicroDuck` + `presets=backlash`. Image tag is read **from the station
manifest**, so editing the manifest is how you version an image rebuild.

## 3. Resume P1 / P3 once it's a GO

```bash
make lint && make check                        # 15 assertions, incl. "data is on the volume"
microk8s kubectl -n microduck-gym exec deploy/station -- bash /data/lab-scripts/fetch-walker.sh
microk8s kubectl -n microduck-gym exec deploy/station -- bash /data/lab-scripts/fetch-assets.sh
make calibrate                                 # P3: writes logs/calibration.tsv + 18-min extrapolation
```
Still unproven and now the point of P1: whether the **Isaac Sim GUI** runs over local X on this VM
(decision D4 / `notes/D5-course-layout.md` evidence item 1).

## 4. Clean shutdown (do this rather than a hard power off)

```bash
sudo microk8s stop            # graceful etcd(dqlite) + apiserver
sudo systemctl stop docker    # flushes the overlay/build cache store
sync
sudo shutdown -h now
```
Everything above is on persistent disk; nothing in this prototype lives only in RAM.

## 5. Backups — and the honest caveat

`/srv/microduck/backup/` (399 MB, refreshed by `make backup`): `repo-<short-sha>.bundle`
(full git history, `git bundle verify` passes),
`IsaacLab-exp-microduck-802b8d5d.tar.gz` (pinned checkout, no GitHub dependency),
`station-pvc-essential.tar.gz` (props + walker + lab data), `cluster-state.yaml`,
`nvidia-smi-q.txt` + driver/docker/microk8s facts, `HEAD.txt`.

**These live on the same virtual disk as the work.** A power-off is safe. A *recreate/provision*
of the VM is not — copy them off-box first:

```bash
scp -r demouser@$(hostname -I | awk '{print $1}'):/srv/microduck/backup ~/Downloads/microduck-gym-backup/
```

Restore (bundle → repo) on any machine:
```bash
git clone /srv/microduck/backup/repo-c42b8fc.bundle microduck-gym && cd microduck-gym
```
Restore station data:
```bash
sudo tar -xzf /srv/microduck/backup/station-pvc-essential.tar.gz -C <pvc-mount-dir>
```

## 6. Rebuild from absolute zero (verified path, ~40–60 min, no secrets needed)

```bash
git clone <bundle-or-repo> microduck-gym && cd microduck-gym
make registry                                            # registry + containerd trust
sudo mkdir -p /srv/microduck/build && sudo chown $USER /srv/microduck/build
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch exp/microduck \
    https://github.com/isaac-sim/IsaacLab.git /srv/microduck/build/IsaacLab
make image                                               # pulls isaac-sim:6.2.0 anonymously
make station && make check
```
Nothing needs an NGC key or HF token (verified). `docker` needs `insecure-registries:
["localhost:32000","192.0.2.10:32000"]` in `/etc/docker/daemon.json` — backup of the edited file
is `/etc/docker/daemon.json.bak`.

## 7. Known open items (unchanged by the shutdown)

1. **Blocker decision** — options A/B/C (`notes/BLOCKER-vgpu-mempool.md`). Plus: written
   confirmation of how the **production** GPUs are provisioned.
2. **D5 front-end** — recommendation is a web course designer for the timed slot, with the
   course-spec loader (~120 lines, reusing upstream `spawn_fixed_prop` + the 8 obstacle slots)
   built first because both front-ends need it (`notes/D5-course-layout.md`).
3. P4/P5 (TensorBoard + Ingress, GPU-return-after-delete, 60-min dry run, fallback videos).
4. Housekeeping: two stale image tags (`-802b8d5`, `-802b8d5d`) and `-stage1` are still in the
   registry; blob deletion is enabled, so `registry` GC can reap them once untagged.
