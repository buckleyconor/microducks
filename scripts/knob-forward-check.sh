#!/usr/bin/env bash
# Does a knob set on my shell actually reach the station, *by the path the wrappers use*?
#
# Two experiments were run, measured and interpreted with a variable that never reached the process:
# `corridor-eval.sh` forwarded a hand-picked list and `corridor-train.sh` forwarded a shorter one.
# Nothing failed, which is the problem — a run with a dropped knob looks exactly like a run with a
# working one. This asks the question in about three seconds instead of four minutes of Kit boot.
#
#   ./scripts/knob-forward-check.sh                      # the usual suspects
#   ./scripts/knob-forward-check.sh CORRIDOR_MOUNT       # just this one
set -euo pipefail
NS=microduck-gym
K="microk8s kubectl"
# shellcheck source=lib-corridor-env.sh
. "$(dirname "$0")/lib-corridor-env.sh"

VARS=("$@")
# CORRIDOR_COURSE_FILE is not a tuning knob but it is the same failure mode: the agenda promises
# participants fine-tune "on their own course", and only this variable makes that true -- a run without it
# looks identical on TensorBoard. Unset locally means SKIP, so listing it costs nothing until someone
# exports it. (Comment sits above the array on purpose: a `#` line inside a backslash-continued array
# literal is a line-continuation question nobody should have to answer at 8pm.)
[ ${#VARS[@]} -gt 0 ] || VARS=(CORRIDOR_MOUNT CORRIDOR_POOL_SLACK CORRIDOR_NUM_PROPS \
                             CORRIDOR_DEST_SPEED CORRIDOR_EPISODE_S CORRIDOR_FIXED CORRIDOR_SEED \
                             CORRIDOR_NCONMAX ENV_STATION_GUI ENV_STATION_FULL \
                             CORRIDOR_COURSE_FILE)

# The eval wrapper passes knobs as `export` statements inside a bash -lc payload; the train wrapper
# passes them as `env` argv. Both shapes are checked, because they break differently: a quoting slip in
# the first drops the value silently, an unset array element in the second fails loudly or not at all.
EXPORTS=$(corridor_forward_exports)
ARGS=()
while IFS= read -r -d '' kv; do ARGS+=("$kv"); done < <(corridor_forward_args)

FAIL=0
for v in "${VARS[@]}"; do
  val="${!v:-}"
  if [ -z "$val" ]; then
    echo "  SKIP $v (not set locally; export it to test forwarding)"
    continue
  fi
  if ! corridor_forward_covers "$v"; then
    echo "  FAIL $v: the forwarder does not carry it locally — lib-corridor-env.sh is not matching it"
    FAIL=1
    continue
  fi
  # Round trip through the pod using the same export-statement shape eval uses. A course path with a
  # space is the interesting case, so the value is compared verbatim rather than by prefix.
  # NB: no semicolon after $EXPORTS — the forwarder's output already ends in "; ", and `; ;` is a bash
  # syntax error on the remote side. This first appeared as an empty result, because the copy of this
  # line had 2>/dev/null on it and ate the message that explained everything. Remote execs keep their
  # stderr here for that reason; three debug cycles today were spent on silenced error text.
  got=$($K -n "$NS" exec deploy/station -- bash -lc "$EXPORTS printf '%s\n' \"\${$v:-}\"" | tail -1)
  if [ "$got" = "$val" ]; then
    echo "  OK   $v=$val  (export-string path)"
  else
    echo "  FAIL $v: local=[$val] pod=[$got]"
    FAIL=1
  fi
  # The argv shape train uses.
  found=0
  for a in "${ARGS[@]}"; do [ "$a" = "$v=$val" ] && found=1; done
  if [ "$found" = 1 ]; then
    echo "  OK   $v=$val  (env-argv path)"
  else
    echo "  FAIL $v: not present as an env-argv pair"
    FAIL=1
  fi
done
if [ "$FAIL" = 0 ]; then
  echo "  knobs reach the station by both paths"
fi
exit $FAIL
