#!/usr/bin/env bash
# Build a portable bundle of everything a *different* machine needs to run the same ducks on the same courses.
#
#   ./scripts/export-for-portable-deploy.sh --out /tmp/microduck-bundle
#   ./scripts/export-for-portable-deploy.sh --out /tmp/bundle --verify   # re-open the tar and check digests
#
# Why a bundle and not just the .pt: a corridor checkpoint is not self-describing. The weights are ~13 MB and
# useless alone — the actor consumes a 1,343-wide observation assembled by *this task's* code (policy group +
# the 8x8 ToF group after its corruption model), the agent cfg names a distribution class that lives in
# `isaaclab_tasks.contrib.microduck_obstacle.agents`, and the behaviour was measured behind one specific sensor
# mount. Copy the weights without the code, the cfg, the courses and the mount and you get either a load error
# or a plausible duck that nobody scored. So this collects the five things that have to agree:
#
#   policies    frozen .pt + their agent.cfg sidecars + house.csv + CURRENT + WARM_START
#   courses     every authored lane (the timestamped copies too — those are what the published cards scored)
#   code        tasks/ : the env, the ToF corruption model, the reward terms, the validator
#   results     results.csv, so a card printed here can be reproduced there
#   manifest    versions, widths, mount, knobs, and the numbers the bundle is claimed to produce
#
# What is deliberately NOT here: the USD assets (fetched by `make mirror` / scripts/fetch-assets.sh, gigabytes,
# and re-fetchable), the container image (this station's image is x86_64; on aarch64 nothing but the artifacts
# above transfer), and the run directories (checkpoints are already copied out by freeze-house.sh).
set -uo pipefail

NS="${NS:-microduck-gym}"
K="microk8s kubectl -n $NS"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT=""
VERIFY=0
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --verify) VERIFY=1; shift ;;
    --policy) EXTRA+=("$2"); shift 2 ;;
    *) echo "usage: $0 --out DIR [--policy <pod path>] [--verify]"; exit 2 ;;
  esac
done
[ -n "$OUT" ] || { echo "usage: $0 --out DIR [--policy <pod path>] [--verify]"; exit 2; }

HOUSE=/data/lab/policies/house
LAB=/data/lab
STAGE="$OUT/stage"
mkdir -p "$STAGE/policies" "$STAGE/courses" "$STAGE/tasks" "$STAGE/results"

pull() {  # pull <pod path> <dest relative>
  local src="$1" dst="$STAGE/$2"
  mkdir -p "$(dirname "$dst")"
  $K exec deploy/station -- cat "$src" > "$dst" 2>/dev/null
  [ -s "$dst" ] || { echo "  [FAIL] empty or missing in the station: $src"; exit 1; }
  printf '  %-52s %8s\n' "$2" "$(du -h "$dst" | cut -f1)"
}

echo "== policies (grader, preload, and every frozen predecessor)"
GRADER=$($K exec deploy/station -- cat "$HOUSE/CURRENT" 2>/dev/null | tr -d '\r' | tail -1)
PRELOAD=$($K exec deploy/station -- cat "$HOUSE/WARM_START" 2>/dev/null | tr -d '\r' | tail -1)
[ -n "$GRADER" ] || { echo "  [FAIL] no CURRENT grader frozen"; exit 1; }
# Every frozen policy, not just CURRENT: the event ships a grader *and* a preload, and a rollback target has to
# be present or the destination machine cannot undo a bad freeze.
FROZEN=$($K exec deploy/station -- bash -lc "ls -1 $HOUSE/*.pt" 2>/dev/null | tr -d '\r')
for p in ${EXTRA[@]+"${EXTRA[@]}"} $FROZEN; do
  [ -n "$p" ] || continue
  b=$(basename "$p")
  pull "$p" "policies/$b"
  # The agent cfg sidecar is what lets a viewer or a fresh OnPolicyRunner rebuild the network. freeze-house.sh
  # copies it beside each frozen policy; if it is missing the .pt loads only inside the run dir it came from.
  side="$(dirname "$p")/${b%.pt}_agent.yaml"
  if $K exec deploy/station -- bash -lc "test -f '$side'" 2>/dev/null; then
    pull "$side" "policies/$(basename "$side")"
  else
    echo "  [warn] no agent cfg beside $b -- it will not load outside its run directory"
  fi
done
pull "$HOUSE/house.csv" "policies/house.csv"
echo "$GRADER" > "$STAGE/policies/CURRENT"
[ -n "$PRELOAD" ] && echo "$PRELOAD" > "$STAGE/policies/WARM_START" || echo "  [warn] no WARM_START pointer (participant blocks will refuse to run)"

echo "== courses"
$K exec deploy/station -- bash -lc "cd $LAB/courses 2>/dev/null && tar cf - *.json" 2>/dev/null | (cd "$STAGE/courses" && tar xf -) \
  || echo "  [warn] no courses to copy"
ls "$STAGE/courses"/*.json >/dev/null 2>&1 && printf '  %s lane files\n' "$(ls "$STAGE/courses"/*.json | wc -l)"

echo "== code the checkpoints cannot load without"
# tasks/ is the contract: observation layout (1,343 wide), the ToF corruption model, the reward terms, and the
# stdlib validator that decides green/red in the editor. A destination machine running a different copy of this
# directory gets a different observation width and either a shape error or a different duck.
tar -cf - -C "$HERE" tasks | (cd "$STAGE" && tar xf -)
printf '  tasks/ from this checkout (%s)\n' "$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo 'not a git repo')"
# The walker task package is the other half of the contract and it is NOT in this repo -- it rides inside the
# station image's Isaac Lab tree. The frozen policies' agent cfg names
# `isaaclab_tasks.contrib.microduck_obstacle.agents.navigation_distribution:MicroDuckBrakingBetaDistribution`,
# and the walking action (gait decoding, velocity limits, the lateral cap) is `mdp/actions.py` in the same
# package. Without it the checkpoint cannot even be instantiated, let alone behave the way it was scored.
WALKER=/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_obstacle
mkdir -p "$STAGE/task-package"
if $K exec deploy/station -- bash -lc "test -d $WALKER" 2>/dev/null; then
  $K exec deploy/station -- bash -lc "cd $(dirname $WALKER) && tar cf - $(basename $WALKER) --exclude __pycache__" 2>/dev/null \
    | (cd "$STAGE/task-package" && tar xf -)
  printf '  contrib/microduck_obstacle (%s, ships as the Isaac Lab task package the cfg imports)\n' \
    "$(du -sh "$STAGE/task-package" | cut -f1)"
else
  echo "  [FAIL] walker task package not found in the station -- the bundle would be unloadable"
  exit 1
fi

echo "== operator scripts"
# Ninety per cent of what makes this station reproducible is in the scripts: the pinned participant recipe, the
# scoring protocol (same lane, same seed, 128 envs), the validator, the freeze/rollback bookkeeping. The repo is
# the real carrier (git sha is in the manifest) -- this copy is for the machine that cannot reach git.
tar -cf - -C "$HERE" --exclude=__pycache__ scripts k8s configs Makefile \
  microduck_gb10_deployment_guide.md microduck_event_guide.md EVENT_RUNBOOK.md PROTOTYPE_SPEC.md \
  2>/dev/null | (cd "$STAGE" && tar xf -)
printf '  scripts/, k8s/, configs/, Makefile, guides\n'

echo "== results"
$K exec deploy/station -- cat "$LAB/results.csv" > "$STAGE/results/results.csv" 2>/dev/null \
  && printf '  results.csv: %s rows\n' "$(($(wc -l < "$STAGE/results/results.csv") - 1))" \
  || echo "  [warn] no results.csv"

echo "== manifest"
{
  echo "generated:      $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "repo git sha:   $(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "grader:         ${GRADER##*/}"
  echo "preload:        ${PRELOAD##*/}"
  $K exec deploy/station -- bash -lc "
    cd /workspace/isaaclab && uv run --no-sync --project /workspace/isaaclab python - <<'PY'
import torch
ck = torch.load('$GRADER', map_location='cpu', weights_only=False)
a, c = ck['actor_state_dict'], ck['critic_state_dict']
aw = [k for k in a if k.endswith('weight')]
cw = [k for k in c if k.endswith('weight')]
print('actor obs width: %d  (must match the destination env exactly)' % a[aw[0]].shape[1])
print('actor layers:    %s -> %d actions' % ('x'.join(str(a[k].shape[0]) for k in aw), a[aw[-1]].shape[0]))
print('critic obs width: %d  layers: %s' % (c[cw[0]].shape[1], 'x'.join(str(c[k].shape[0]) for k in cw)))
print('obs_normalizer shipped in the checkpoint:', any('obs_norm' in k for k in a))
print('iteration counter: %s' % ck['iter'])
PY" 2>/dev/null | sed 's/^/                /'
  echo "station python:   $( $K exec deploy/station -- bash -lc 'cd /workspace/isaaclab && uv run --no-sync python -c "import torch;print(torch.__version__, torch.version.cuda)"' 2>/dev/null | tail -1)"
  echo "station machine:  $( $K exec deploy/station -- uname -sm 2>/dev/null | tr -d '\r')"
  echo "measured here:    $( $K exec deploy/station -- nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tr -d '\r' | head -1)"
  cat <<'NOTE'
required env on the destination (these are behaviour, not preference):
  CORRIDOR_MOUNT=forward     both graded policies were trained behind the forward ToF mount
  CORRIDOR_DEST_SPEED unset  crawl-only. Commanded at 0.32-0.40 m/s the grader regresses to 25.1% arrived.
  PYTHONPATH=<this bundle>/tasks   sitecustomize.py registers IsaacContrib-Corridor-MicroDuck; that is the whole
                             integration on this station too (mounted read-only at /data/lab-tasks).
  task-package/              install contrib/microduck_obstacle into isaaclab_tasks/contrib/. The agent cfg
                             imports its distribution class and its mdp/actions.py IS the walking action.
  arrival tolerance          derived from the command's own destination_tolerance (0.20 m) since 2026-11-30.
                             An older checkout defaults to 0.10 m, which makes `arrived` unreachable and
                             reports ~1% for a duck that finishes ~46% of the time.
  terminations.arrived       must be time_out, not terminated, or arriving pays nothing and costs 30.
numbers the bundle is claimed to produce, on participant-demo.json at crawl, 128 envs:
  grader   76.8% +-2.6 arrived, 20.8% crashed (n=1,010; independent re-run 78.1% / 19.4%, n=971)
  preload  54.6% +-2.6 arrived, 10.7% crashed
  one participant block (240 iters warm from the preload) lands 58-78% arrived, 7-24% crashed
  throughput here: 3.84-4.11 s/iter at 2,048 envs on an RTX Pro 6000 vGPU slice, 31.0 GiB peak
  -> RE-MEASURE throughput on the destination before quoting any iteration count or agenda slot.
NOTE
} > "$STAGE/MANIFEST.txt"
cat "$STAGE/MANIFEST.txt" | sed 's/^/  /'

( cd "$STAGE" && find . -type f ! -name MANIFEST.sha256 -exec sha256sum {} + | sort -k2 > MANIFEST.sha256 )
echo "  digests: $(wc -l < "$STAGE/MANIFEST.sha256") files"

TAR="${OUT%/}.tar.gz"
tar -czf "$TAR" -C "$STAGE" .
echo
echo "bundle: $TAR  ($(du -h "$TAR" | cut -f1))"
sha256sum "$TAR" | tee "${TAR}.sha256" | sed 's/^/  /'

if [ "$VERIFY" = 1 ]; then
  tmp=$(mktemp -d)
  tar -xzf "$TAR" -C "$tmp"
  ( cd "$tmp" && sha256sum -c MANIFEST.sha256 ) > /dev/null 2>&1 \
    && echo "verify: every file in the tar matches its recorded digest" \
    || { echo "verify: DIGEST MISMATCH"; exit 1; }
  [ -s "$tmp/policies/CURRENT" ] && [ -s "$tmp/policies/WARM_START" ] \
    && echo "verify: grader and preload pointers present" || { echo "verify: pointers missing"; exit 1; }
  rm -rf "$tmp"
fi
echo
echo "next: read microduck_gb10_deployment_guide.md on the destination -- the artifacts transfer, the"
echo "      container image does not, and the scripts in this repo shell into a pod."
