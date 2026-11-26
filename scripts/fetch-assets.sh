#!/usr/bin/env bash
# P2 — pull the pinned SimReady prop subset used by the MicroDuck course tasks.
# Runs INSIDE the station container. Pinned to the revision upstream itself pins in the
# MicroDuck obstacle-avoidance write-up, so a prop refresh cannot silently change
# collision meshes mid-event (risk R3/R4).
set -euo pipefail

REVISION="${SIMREADY_REVISION:-9d4556bfe80868c1d27a7a7ba1c2774e63e8cedd}"
DEST="${ASSET_DIR:-/data/lab/assets/simready}"
DATASET="nvidia/simready-assets"

PROPS=(
  box_cardboard_a01
  trashCan_office_black_a03
  table_bedside_b01
)

mkdir -p "$DEST"
cd "$DEST"

args=()
for p in "${PROPS[@]}"; do args+=(--include "${p}/*"); done

# Public dataset, no token required (decision D3: prototype builds without secrets).
uvx --from huggingface-hub hf download "$DATASET" \
  --repo-type dataset \
  --revision "$REVISION" \
  "${args[@]}" \
  --local-dir "$DEST"

echo
echo "== verification =="
for p in "${PROPS[@]}"; do
  if [ -d "$DEST/$p" ]; then
    n=$(find "$DEST/$p" -type f | wc -l)
    usd=$(find "$DEST/$p" -name '*.usd*' | head -3 | tr '\n' ' ')
    sz=$(du -sh "$DEST/$p" | cut -f1)
    echo "  OK  $p  files=$n size=$sz usd=${usd:-<none!>}"
  else
    echo "  MISSING $p" >&2
    exit 1
  fi
done

# Upstream references one specific file per package, e.g.
#   box_cardboard_a01/simready_usd/sm_box_cardboard_a01_01.usd
# (isaaclab_tasks/contrib/microduck_obstacle/obstacle_avoidance_env_cfg.py). If these exact
# paths are absent the download 'succeeded' but the env will still fail to spawn.
echo
echo "== exact USD paths the task asks for =="
missing=0
for p in "${PROPS[@]}"; do
  want="$DEST/$p/simready_usd/sm_${p}_01.usd"
  if [ -f "$want" ]; then echo "  OK  ${want#$DEST/}"; else echo "  MISSING ${want#$DEST/}"; missing=1; fi
done
[ "$missing" = 0 ] || echo "  !! curated prop USDs not at the paths upstream expects" >&2

echo
echo "== physics metadata spot-check (collision / mass / friction) =="
uv run --project /workspace/isaaclab --no-sync python - "$DEST" <<'PY'
import sys, pathlib
from pxr import Usd, UsdPhysics, UsdShade, Sdf
root = pathlib.Path(sys.argv[1])
for prop in sorted(p for p in root.iterdir() if p.is_dir()):
    usds = [p for p in prop.rglob("*") if p.suffix in (".usd", ".usda", ".usdc")]
    if not usds:
        print(f"  {prop.name}: no USD file"); continue
    stage = Usd.Stage.Open(str(max(usds, key=lambda p: p.stat().st_size)))
    n_col = n_rig = n_mat = 0
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI): n_col += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.MassAPI): n_rig += 1
        if UsdShade.Material.CanApply(prim): n_mat += 1
    print(f"  {prop.name}: prims={len(list(stage.Traverse()))} collision={n_col} rigidbody_or_mass={n_rig} materials={n_mat}")
PY

echo
echo "assets root: $DEST"
du -sh "$DEST"
