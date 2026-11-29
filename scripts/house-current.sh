#!/usr/bin/env bash
# Print the frozen house policy the station grades with, and nothing else.
#
# CURRENT holds a path and no other text, so this is a read rather than a parse -- but it has to happen in the
# pod, and every caller otherwise re-invents a `kubectl exec ... cat` with slightly different quoting. The
# ledger beside it records the ToF mount that policy was trained behind; gui-play.sh reads that and refuses to
# watch a policy through a sensor it never had.
set -uo pipefail
NS="${NS:-microduck-gym}"
microk8s kubectl -n "$NS" exec deploy/station -- cat /data/lab/policies/house/CURRENT 2>/dev/null | tr -d '\r'
