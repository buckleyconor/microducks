#!/usr/bin/env bash
# Run the pod-shaped operator scripts on a bare host (GB10 deployment shape A) with no script edits.
#
#   ./scripts/station-local.sh ./scripts/house-current.sh WARM_START
#   ./scripts/station-local.sh ./scripts/participant-block.sh 20
#   PATH="$(./scripts/station-local.sh --print-dir):$PATH" make check     # for the Makefile targets
#
# Why a shim and not a `STATION=local` branch in every script: all 41 station calls in scripts/ have exactly
# one shape, `microk8s kubectl [-n NS] exec deploy/station -- <cmd>`, 39 of them through a `$K` variable and 2
# written out. Teaching 24 scripts about a second transport means 24 chances to miss one, and the ones that
# fail silently are the read-backs -- pointer resolution, the ledger lookups -- which are precisely the calls
# whose silence produces a plausible wrong number. So this puts a `microk8s` earlier on PATH that strips the
# pod prefix and runs `<cmd>` in the caller's shell instead.
#
# What it does NOT do: pretend to be a cluster. Anything that is not `kubectl exec deploy/station` is handed
# to the real binary, so `make registry`, `make station`, device-plugin checks and port-forwards still mean
# what they meant -- they just fail on a host with no cluster, which is the honest answer.
#
# The local exec runs as the invoking user, not root: it replaces a pod whose runtime user was uid 1000, and
# everything under /data/lab is owned by that same uid after scripts/gb10-bootstrap-paths.sh.
set -uo pipefail

SELF="$(readlink -f "$0")"
SHIM_DIR="${STATION_LOCAL_SHIM_DIR:-${TMPDIR:-/tmp}/microduck-station-local}"

real_microk8s() {
  local c d
  for c in /snap/bin/microk8s /usr/local/bin/microk8s /usr/bin/microk8s; do
    [ -x "$c" ] && { printf '%s\n' "$c"; return 0; }
  done
  local IFS=:
  for d in $PATH; do
    [ "$d" = "$SHIM_DIR" ] && continue
    [ -x "$d/microk8s" ] && { printf '%s\n' "$d/microk8s"; return 0; }
  done
  return 1
}

# ---------------------------------------------------------------- shim mode (invoked as `microk8s`)
if [ "$(basename "$0")" = "microk8s" ]; then
  REAL="$(real_microk8s)" || { echo "station-local: no real microk8s binary found" >&2; exit 127; }
  [ "${1:-}" = "kubectl" ] || exec "$REAL" "$@"
  shift
  while [ "${1:-}" = "-n" ] || [ "${1:-}" = "--namespace" ]; do shift 2; done
  [ "${1:-}" = "exec" ] || exec "$REAL" kubectl "$@"
  shift
  target="${1:-}"; shift || true
  case "$target" in
    deploy/station|pod/station*) ;;
    *) echo "station-local: '$target' is not the station -- deferring to the real cluster" >&2
       exec "$REAL" kubectl exec "$target" "$@" ;;
  esac
  [ "${1:-}" = "--" ] && shift
  # `bash -lc "<script>"` is how the pod calls run; keep the string intact rather than re-splitting argv.
  if [ "${1:-}" = "bash" ] && { [ "${2:-}" = "-lc" ] || [ "${2:-}" = "-c" ]; }; then
    shift 2; exec bash -c "${1:-}"
  fi
  exec "$@"
fi

# ---------------------------------------------------------------- operator mode
mkdir -p "$SHIM_DIR"
ln -sf "$SELF" "$SHIM_DIR/microk8s"
export STATION_LOCAL_SHIM_DIR="$SHIM_DIR"

if [ "${1:-}" = "--print-dir" ]; then printf '%s\n' "$SHIM_DIR"; exit 0; fi
[ $# -gt 0 ] || { echo "usage: $0 <command> [args...]   |   $0 --print-dir" >&2; exit 2; }

echo "station-local: running against the host filesystem, not a cluster (shim: $SHIM_DIR)" >&2
PATH="$SHIM_DIR:$PATH" exec "$@"
