#!/usr/bin/env bash
# One implementation of "get my CORRIDOR_* knobs into the station pod".
#
# Why this exists as a file rather than two copies of a for-loop: two experiments were run, measured and
# interpreted with a variable that never reached the process. `corridor-eval.sh` forwarded a hand-picked
# list (COURSE, TRACE, TELEPORT_Y) and `corridor-train.sh` forwarded a shorter one (FIXED, SEED), so
# CORRIDOR_DEST_SPEED in eval and CORRIDOR_POOL_SLACK / CORRIDOR_MOUNT in training were silently
# dropped. Nothing failed. The run printed plausible numbers, and the difference being measured was the
# difference between two identical configurations. That is the worst possible failure mode for a lab
# harness, and it is only fixable by there being one forwarder that everything uses and one test that
# covers it.
#
# Sourced, not executed.

# Every CORRIDOR_* exported by the caller. Matching a prefix rather than a name list is the point: a new
# knob becomes live the moment it is read in the task code, with no shell edit in between.
corridor_env_pairs() {
  env -0 | grep -zE '^CORRIDOR_[A-Z_0-9]+=' || true
}

# For `kubectl exec ... -- env A=1 B=2 bash -lc ...`: NUL-separated pairs turned into argv words.
corridor_forward_args() {
  local kv
  while IFS= read -r -d '' kv; do printf '%s\0' "$kv"; done < <(corridor_env_pairs)
}

# For a `bash -lc "<script string>"` payload: the same pairs as `export X='v'; ` statements. Values are
# quoted single-quoted with the standard '\'-escape, because a course path with a space must survive.
corridor_forward_exports() {
  local kv name val out=""
  while IFS= read -r -d '' kv; do
    name=${kv%%=*}
    val=${kv#*=}
    out+="export ${name}='${val//\'/\'\\\'\'}'; "
  done < <(corridor_env_pairs)
  printf '%s' "$out"
}

# Assert that a named variable would actually be carried. Used by knob-forward-check.sh and by the P5
# preflight, so "did the knob work?" is answerable without spending four minutes on a Kit boot.
corridor_forward_covers() {
  local want=$1
  corridor_env_pairs | tr '\0' '\n' | grep -qE "^${want}=" || return 1
  corridor_forward_exports | grep -qE "export ${want}=" || return 1
}
