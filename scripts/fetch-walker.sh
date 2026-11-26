#!/usr/bin/env bash
# P1 — fetch + smoke-test the pretrained MicroDuck WALKER policy (guide §Step 9).
# Runs INSIDE the station container.
#
# Upstream fetches the walker as a side effect of a `play` with `--checkpoint pretrained`;
# that also proves the checkpoint loads against the task's actor/critic shapes
# (61-input actor, 76-input critic, [512,256,128] MLP — guide §3) before anyone tries to
# warm-start from it. This is the offline-readiness gate for risk R4: after this runs, the
# walker and the MicroDuck robot USD are both on the persistent volume.
set -euo pipefail

TASK="${TASK:-IsaacContrib-Velocity-Rough-MicroDuck}"
PRESET="${PRESET:-backlash}"
OUT="${VIDEO_DIR:-/data/lab/videos}"
mkdir -p "$OUT"

cd /workspace/isaaclab

echo "== play with --checkpoint pretrained (downloads walker, loads it, simulates)"
set +e
uv run --project /workspace/isaaclab --no-sync isaaclab play \
  --task "$TASK" \
  --rl_library rsl_rl \
  --checkpoint pretrained \
  --num_envs 1 \
  --visualizer none \
  --video newton_gl \
  --video_length 60 \
  "presets=${PRESET}" 2>&1 | tail -40
rc=$?
set -e

echo
echo "== artifacts landed where? =="
echo "-- cached pretrained checkpoints --"
find /workspace/isaaclab/.pretrained_checkpoints -maxdepth 6 -type f \
  \( -name '*.pt' -o -name '*.onnx' -o -name '*.json' \) -printf '%10s  %p\n' 2>/dev/null | tail -10 || \
  echo "  (no .pretrained_checkpoints tree yet)"
echo "-- exported ONNX (deployable form) --"
find /workspace/isaaclab -path '*exported*' -name '*.onnx' -printf '%10s  %p\n' 2>/dev/null | head -5 || true
echo "-- recorded videos --"
find "$OUT" /workspace/isaaclab/logs /workspace/isaaclab/logs -name '*.mp4' -newermt '-30 minutes' \
  -printf '%10s  %p\n' 2>/dev/null | sort -u | head -5 || true
echo "-- warm-start cache footprint (offline readiness) --"
du -sh /root/.cache/ov /workspace/isaaclab/.pretrained_checkpoints 2>/dev/null | sed 's/^/  /' || true

echo
echo "play rc=${rc}  (rc!=0 means the smoke run failed — video/artifact list above tells you how far it got)"
[ "$rc" -eq 0 ] || exit "$rc"
