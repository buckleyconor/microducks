#!/usr/bin/env bash
# Print a frozen house policy path, and nothing else: `house-current.sh` for the grader,
# `house-current.sh WARM_START` for the participant preload.
#
# CURRENT holds a path and no other text, so this is a read rather than a parse -- but it has to happen in the
# pod, and every caller otherwise re-invents a `kubectl exec ... cat` with slightly different quoting. The
# ledger beside it records the ToF mount that policy was trained behind; gui-play.sh reads that and refuses to
# watch a policy through a sensor it never had.
#
# The pointer name is an argument with a whitelist rather than a free path on purpose. Ignoring an unknown
# argument and printing CURRENT anyway would be the worst possible failure here: a facilitator asking for the
# preload would be handed the grader, and every later command would look like it succeeded.
set -uo pipefail
NS="${NS:-microduck-gym}"
POINTER="${1:-CURRENT}"
case "$POINTER" in CURRENT|WARM_START) ;; *) echo "usage: $0 [CURRENT|WARM_START]" >&2; exit 2 ;; esac
microk8s kubectl -n "$NS" exec deploy/station -- cat "/data/lab/policies/house/$POINTER" 2>/dev/null | tr -d '\r'
