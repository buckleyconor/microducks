#!/usr/bin/env python3
"""Per-term reward breakdown for an rsl_rl run: first / last / max of every Episode_Reward term.

Because console "Mean reward" is a sum, and a sum hides the thing you are actually asking. Two runs
can both sit at 24 and one is arriving and colliding rarely while the other never arrives and is
being saved by a progress term that pays for walking forward. This prints the terms separately so
that difference is visible in ten seconds instead of never.

Usage: tb-terms.py [run_dir]        (default: the newest run under the default rsl_rl root)
"""

import glob
import os
import sys

from tensorboard.backend.event_processing import event_accumulator

DEFAULT_ROOT = "/workspace/isaaclab/logs/rsl_rl"


def newest_run() -> str:
    candidates = sorted(glob.glob(f"{DEFAULT_ROOT}/*/*/events.out.tfevents.*"), key=os.path.getmtime)
    if not candidates:
        raise SystemExit(f"no tfevents under {DEFAULT_ROOT} -- pass a run directory")
    return os.path.dirname(candidates[-1])


def main() -> int:
    run = sys.argv[1] if len(sys.argv) > 1 else newest_run()
    print(f"run: {run}")
    ea = event_accumulator.EventAccumulator(run, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    terms = sorted(t for t in tags if t.startswith("Episode_Reward/"))
    if not terms:
        print("  no Episode_Reward/* scalars in this run")
        return 1
    width = max(len(t.split("/", 1)[1]) for t in terms)
    for tag in terms:
        values = [s.value for s in ea.Scalars(tag)]
        name = tag.split("/", 1)[1]
        print(f"  {name:<{width}}  first {values[0]:8.2f}   last {values[-1]:8.2f}   max {max(values):8.2f}")
    extras = [t for t in ("Episode/length", "Train/mean_episode_length") if t in tags]
    for tag in extras:
        print(f"  {tag}: {[s.value for s in ea.Scalars(tag)][-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
