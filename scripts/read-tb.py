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


CONSOLE_LENGTHS: list[float] = []


def console_curve(run: Path) -> list[float]:
    """rsl_rl's own per-iteration "Mean reward" line, from the run's monitor train.log.

    Needed because this rsl_rl build logs no mean_reward scalar for the obstacle task either, and
    summing Episode_Reward/* there does NOT reconstruct it (measured: terms sum to -0.45 while the
    console reports +14.8 for the same iteration -- the task puts most of its reward outside the
    terms rsl_rl echoes). Console numbers are the authoritative curve, so read them.
    """
    # run dirs are <exp>/<YYYY-MM-DD>_<HH-MM-SS>; monitor dirs end with <YYYYMMDD>-<HHMMSS>.
    # The monitor stamp is taken a few seconds BEFORE the app writes its run dir, and they can
    # straddle a minute boundary, so match on the date and take the closest time -- an exact
    # string match silently finds nothing and the honest curve goes missing.
    digits = "".join(c for c in run.name if c.isdigit())
    date, want = digits[:8], int(digits[8:14])

    def clock(hhmmss: int) -> int:
        return hhmmss // 10000 * 3600 + hhmmss // 100 % 100 * 60 + hhmmss % 100

    best, best_gap = None, None
    for log in Path("/data/lab/logs/monitor").glob(f"*-{date}-*/train.log"):
        got = clock(int(log.parent.name.rsplit("-", 1)[-1][-6:]))
        gap = abs(got - clock(want))
        if best_gap is None or gap < best_gap:
            best, best_gap = log, gap
    if best is not None and best_gap <= 180:
        text = best.read_text(errors="ignore")
        import re

        vals = [float(v) for v in re.findall(r"Mean reward: (-?[0-9.]+)", text)]
        lens = [float(v) for v in re.findall(r"Mean episode length: (-?[0-9.]+)", text)]
        CONSOLE_LENGTHS[:] = lens
        if vals:
            return vals
    return []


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

    console = console_curve(run)
    if console:
        k = max(1, len(console) // 8)
        bands = [sum(console[i:i + k]) / len(console[i:i + k]) for i in range(0, len(console), k)]
        print(f"  {'>> mean reward (rsl_rl console)':<42} {console[0]:>10.2f} -> {console[-1]:>10.2f}"
              f"  ({console[-1] - console[0]:+.2f} over {len(console)} iters)")
        print(f"  {'':<42} banded (mean of {k} iters): " + " ".join(f"{b:.1f}" for b in bands))
        if len(CONSOLE_LENGTHS) == len(console):
            lb = [sum(CONSOLE_LENGTHS[i:i + k]) / len(CONSOLE_LENGTHS[i:i + k])
                  for i in range(0, len(CONSOLE_LENGTHS), k)]
            # Episode length is the honest "is it still standing/walking" read: reward can be earned
            # by tactics nobody wants, a duck that keeps walking for 900 steps cannot be faked.
            print(f"  {'':<42} episode length:     " + " ".join(f"{b:.0f}" for b in lb))
        peak = max(range(len(bands)), key=lambda i: bands[i])
        if peak < len(bands) - 1 and bands[peak] - bands[-1] > 0.25 * abs(bands[peak]):
            print(f"  {'':<42} NOTE: peaked at band {peak + 1}/{len(bands)} ({bands[peak]:.1f}) and fell to "
                  f"{bands[-1]:.1f} -- the last band is not the best checkpoint")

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
