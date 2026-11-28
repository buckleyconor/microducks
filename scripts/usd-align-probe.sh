#!/usr/bin/env bash
# Is the dead viewport a USD-version problem, or something the image is simply missing?
#
# X13 recorded "pin usd-core to a 25.11-series build and re-run gui-proof.sh" as the candidate fix.
# Two things turned out to be wrong with that note, which is why this probe exists instead of a pin:
#
#   * `usd-core` is not installed. The venv's `pxr` comes from `usd-exchange` 3.0.1, which bundles
#     USD 0.26.8, while the renderer plugins want pxrInternal_v0_25_11 symbols.
#   * `libomni.usdMdl.so`, the other thing the loader complained about, is not present anywhere in the
#     image tree. No version change conjures a missing file.
#
# So the probe shadows pxr with a real 25.11 wheel on PYTHONPATH -- cheap, reversible, never touches
# the venv -- and asks the narrow question: does `omni.hydra.rtx` load? It deliberately does NOT
# re-run the full three-part gui-proof.sh (window exists / pixels change / still alive at 180 s);
# that costs 10 minutes and only matters if extension loading succeeds first.
#
#   ./scripts/usd-align-probe.sh            # control arm then 25.11 arm, ~3 min each
#
# Verdicts:
#   both arms fail the same way -> not a version problem. The image lacks renderer artifacts;
#                                 the only real remediation is a different base image.
#   only the control arm fails  -> USD alignment IS the fix. Then decide whether a wheel-set swap
#                                 is worth re-running every measurement in the spec.
#   both arms pass              -> whatever broke has since been fixed elsewhere; re-run gui-proof.sh.
set -uo pipefail

NS=microduck-gym
K() { microk8s kubectl "$@"; }   # a function, not `K=microk8s kubectl` -- see corridor-eval.sh
RUNSECONDS="${RUNSECONDS:-170}"
TASK="${TASK:-IsaacContrib-Velocity-Rough-MicroDuck}"
WHEEL_VERSION="${WHEEL_VERSION:-25.11}"
OUT=/data/lab/logs/usd-align
VENV_PY=/opt/isaaclab-venv/bin/python3

in_station() { K -n "$NS" exec deploy/station -- bash -lc "$1"; }

echo "== precondition: which pxr does each arm actually import?"
in_station "
  mkdir -p $OUT/2511 && cd $OUT/2511
  if [ ! -d pxr ]; then
    $VENV_PY -m pip download 'usd-core==$WHEEL_VERSION' --no-deps -d . >/dev/null 2>&1
    W=\$(ls usd_core-*.whl | head -1)
    [ -n \"\$W\" ] || { echo 'FAIL: could not download usd-core==$WHEEL_VERSION'; exit 1; }
    unzip -q \"\$W\" -d unpacked
    mv unpacked/pxr .
  fi
  echo -n '  control (venv pxr): '
  $VENV_PY -c 'import pxr.Usd as U; print(U.GetVersion())'
  echo -n '  shadow  (25.11 pxr): '
  PYTHONPATH=$OUT/2511 $VENV_PY -c 'import pxr.Usd as U; print(U.GetVersion())'
"

arm() {   # $1 = label, $2 = extra PYTHONPATH prefix (may be empty)
  local label="$1" prefix="$2" log="$OUT/$3.log"
  echo
  echo "== arm: $label  (${RUNSECONDS}s cap, kit viewport)"
  in_station "
    cd /workspace/isaaclab
    timeout $RUNSECONDS env PYTHONPATH='${prefix}:/data/lab-tasks' \\
      uv run --project /workspace/isaaclab --no-sync \\
      isaaclab play --task '$TASK' --rl_library rsl_rl --checkpoint pretrained \\
      --num_envs 1 --viz kit 'presets=backlash' > $log 2>&1
    echo \"  exit=\$?\"
    for pat in 'libomni.usdMdl' 'pxrInternal_v0_25_11' 'hydra.rtx' 'Starting kit application' 'Rendering with'; do
      n=\$(grep -ac -- \"\$pat\" $log 2>/dev/null || true)
      printf '  %-32s %s\n' \"\$pat\" \"\$n\"
    done
    grep -aoE 'undefined symbol: [A-Za-z0-9_]+' $log 2>/dev/null | sort -u | head -3 | sed 's/^/    /'
  "
}

arm "control (venv USD 26.8)" "" control
arm "shadow (USD $WHEEL_VERSION)" "$OUT/2511" shadow2511

echo
echo "== interpretation"
echo "  Compare the two arms line by line. If the shadow arm no longer reports the"
echo "  pxrInternal_v0_25_11 symbol error but still reports the missing usdMdl library, the"
echo "  version note in X13 was half right and the image is still short an artifact."
echo "  Full proof, if either arm gets this far: ./scripts/gui-proof.sh"
