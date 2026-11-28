#!/usr/bin/env bash
# P2 — pull the pinned SimReady prop subset used by the MicroDuck course tasks.
# Runs INSIDE the station container. Pinned to the revision upstream itself pins in the
# MicroDuck obstacle-avoidance write-up, so a prop refresh cannot silently change
# collision meshes mid-event (risk R3/R4).
set -euo pipefail

REVISION="${SIMREADY_REVISION:-9d4556bfe80868c1d27a7a7ba1c2774e63e8cedd}"
# SIMREADY_ASSET_ROOT in isaaclab_tasks/contrib/microduck_obstacle is <repo>/assets/simready,
# so the download target is the repo path (PVC-backed), not a scratch dir.
DEST="${ASSET_DIR:-/workspace/isaaclab/assets/simready}"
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
echo "== physics metadata spot-check (collision / mass / materials) =="
# Measured on these packages: the root composition carries geometry + rigid bodies, but
# collision and mass live ONLY in the per-engine payload layers (instances_newton.usda /
# instances_mujoco.usda / instances_physx.usda). Checking the root stage alone reports
# collision=0 for every SimReady asset -- the guide's §Step 7.2 checklist is only meaningful
# against the engine payload. This is also why upstream spawns via spawn_fixed_prop instead of
# shipping prepared USDs ("no prepared local USDs are needed").
uv run --project /workspace/isaaclab --no-sync python - "$DEST" <<'PY'
import sys, pathlib
from pxr import Usd, UsdPhysics, UsdShade
root = pathlib.Path(sys.argv[1])
ENGINE_LAYER = "instances_newton.usda"   # matches physics=newton_mjwarp, the only MicroDuck backend
for prop in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
    stage_file = prop / "simready_usd" / f"sm_{prop.name}_01.usd"
    layer_file = prop / "simready_usd" / "payloads" / ENGINE_LAYER
    if not stage_file.exists():
        print(f"  !! {prop.name}: root USD missing"); continue
    if not layer_file.exists():
        print(f"  !! {prop.name}: no {ENGINE_LAYER} -- physics layer absent"); continue
    root_stage = Usd.Stage.Open(str(stage_file))
    n_mat = sum(1 for p in root_stage.Traverse() if p.GetTypeName() == "Material")
    n_bound = sum(1 for p in root_stage.Traverse() if p.HasAPI(UsdShade.MaterialBindingAPI))
    eng = Usd.Stage.Open(str(layer_file))
    prims = list(eng.Traverse())
    n_col = sum(1 for p in prims if p.HasAPI(UsdPhysics.CollisionAPI))
    n_mass = sum(1 for p in prims if p.HasAPI(UsdPhysics.MassAPI))
    ok = "OK " if n_col and n_mass else "!! "
    print(f"  {ok}{prop.name}: root[materials={n_mat} bound={n_bound}] "
          f"{ENGINE_LAYER}[collision={n_col} mass={n_mass}]")
PY

echo
echo "assets root: $DEST"
du -sh "$DEST"
