#!/usr/bin/env python3
"""Print the scalars that matter from a run's TensorBoard event files.

Used after each calibration cell and after every participant run, so "did it improve?" is
answered with numbers instead of by watching a duck. Reads rsl_rl's own logged scalars, so
it works on whatever the pinned Isaac Lab / rsl_rl version writes, tolerant of key renames.

usage (inside station): read-tb.py [run_dir] [--last N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Preferred first: the curve that answers "did the warm start help?".
PREFERRED = [
    "train/mean_reward",
    "Rewards/mean_reward",
    "train/reward",
    "Rewards/episode_reward",
    "Metrics/mean_episode_length",
    "train/mean_episode_length",
    "Loss/value_loss",
    "Loss/policy_loss",
    "train/time_fps",
    "time/iteration_time",
    "Learning/iteration_time",
]


def newest_run(root: Path) -> Path | None:
    cands = [d for d in root.glob("*/*/events.out.tfevents.*")] if root.exists() else []
    if not cands:
        cands = list(root.rglob("events.out.tfevents.*")) if root.exists() else []
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime).parent


def load(run: Path) -> dict[str, list[tuple[int, float]]]:
    ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
    ea.Reload()
    out: dict[str, list[tuple[int, float]]] = {}
    for tag in ea.Tags().get("scalars", []):
        pts = [(s.step, s.value) for s in ea.Scalars(tag)]
        if pts:
            out[tag] = pts
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default="/workspace/isaaclab/logs/rsl_rl")
    ap.add_argument("--last", type=int, default=6, help="print N points (first, then last N)")
    ap.add_argument("--all", action="store_true", help="print every tag, not the headline set")
    args = ap.parse_args()

    root = Path(args.run_dir)
    run = root if (root / "events.out.tfevents.0").exists() or any(root.glob("events.out.tfevents.*")) else newest_run(root)
    if run is None:
        print(f"no tensorboard event files under {root}", file=sys.stderr)
        return 1
    print(f"run: {run}")
    scalars = load(run)
    if not scalars:
        print("  (no scalars found)")
        return 1

    ordered = [t for t in PREFERRED if t in scalars] + sorted(t for t in scalars if t not in PREFERRED)

    # The headline the agenda needs is "did the warm start actually improve the policy?".
    # This rsl_rl build logs no train/mean_reward-style tag -- it logs the reward TERMS, so the
    # total has to be summed here or the answer never appears and people eyeball air_time.
    terms = [t for t in scalars if t.startswith("Episode_Reward/")]
    if terms:
        # Per-iteration sums, not just endpoints: the first logged point is taken after one
        # iteration, when few episodes have terminated, so an endpoint-only read of a warm start
        # reports the estimator warming up as if it were learning. The tail shows which it is.
        steps = {t: dict(scalars[t]) for t in terms}
        common = sorted(set.intersection(*(set(d) for d in steps.values())))
        totals = [(s, sum(steps[t][s] for t in terms)) for s in common]
        if totals:
            first, last = totals[0][1], totals[-1][1]
            span = totals[-1][0] - totals[0][0]
            print(f"  {'>> episode reward (sum of terms)':<42} {first:>10.4f} -> {last:>10.4f}"
                  f"  ({last - first:+.4f} over {span} steps)")
            show = totals[:1] + totals[-args.last:]
            print(f"  {'':<42} tail: " + " ".join(f"{v:.2f}" for _, v in show))
            print(f"  {'':<42} summed over {len(terms)} Episode_Reward/* tags, "
                  f"{len(totals)} iterations where all of them logged")

    shown = ordered if args.all else ordered[: min(len(ordered), 14)]
    for tag in shown:
        pts = scalars[tag]
        first, last = pts[0][1], pts[-1][1]
        tail = pts[-args.last :] if len(pts) > args.last else pts
        trend = " ".join(f"{v:.3f}" for _, v in tail)
        delta = ""
        if len(pts) > 1:
            # Percent change from a term that starts at ~0 is arithmetically true and
            # operationally useless (+19481%), which is what a penalty term looks like when it
            # switches on. Absolute delta is the readable number for those.
            if abs(first) > 1e-4:
                delta = f"  ({(last - first) / abs(first) * 100:+.1f}% over {pts[-1][0] - pts[0][0]} steps)"
            else:
                delta = f"  ({last - first:+.4f} from ~0 over {pts[-1][0] - pts[0][0]} steps)"
        print(f"  {tag:<42} {first:>10.4f} -> {last:>10.4f}{delta}")
        print(f"  {'':<42} tail: {trend}")
    hidden = len(ordered) - len(shown)
    if hidden > 0:
        print(f"\n  not shown ({hidden}): {', '.join(ordered[len(shown):])}")
        print("  re-run with --all to see them")
    print(f"\n  tags available: {len(scalars)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
