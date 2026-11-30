#!/usr/bin/env python3
"""Join scored rollouts to validator difficulty: margin -> arrival rate, with error bars.

    ./scripts/arrival-curve.py --block 'ladder-.*|shootout-.*|strictradius.*'

Two things this exists to stop. First, an arrival percentage printed without its episode count: 46.9% from
1,157 episodes and 0.9% from 285 are not the same kind of number, and the second one is not evidence of
anything. The episode count is recovered here from `arrivals_n / arrived_pct`, which `log-result.sh`
already records, and the 95% interval is a binomial half-width. Second, comparing policies across lanes:
`difficulty.margin_m` is printed by the validator at scoring time, but it lives in a different place from
the rollout result, so the pairing is easy to lose and the pairing is the whole claim ("your course's
arrival rate is a function of its clearance").

Read-only. It `cat`s `results.csv` and the course JSONs out of the station over kubectl.
"""
import argparse
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tasks"))
from microduck_gym import corridor  # noqa: E402

NS = os.environ.get("NS", "microduck-gym")
K = ["microk8s", "kubectl", "-n", NS, "exec", "deploy/station", "--"]


def pod_cat(path: str) -> str:
    out = subprocess.run(K + ["cat", path], capture_output=True, text=True, check=True)
    return out.stdout


def rows(block_filter: str):
    import csv
    import re

    text = pod_cat("/data/lab/results.csv")
    for r in csv.DictReader(text.splitlines()):
        if block_filter and not re.fullmatch(block_filter, r.get("block", "")):
            continue
        yield r


def margin(path: str) -> float:
    """Validator margin for a course JSON pulled out of the station. Same slot-keyed reader the scoring
    preview uses (copied, not imported: `course-score.py` has a dash in its name and the whole point of
    `corridor.py` is that it is stdlib-only and runs without Isaac)."""
    try:
        spec = json.loads(pod_cat(path if path.startswith("/") else "/data/lab/" + path))
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return float("nan")
    props = [
        {"prop": e["prop"], "x": float(e["x"]), "y": float(e["y"]), "yaw_deg": float(e.get("yaw_deg", 0.0))}
        for e in (spec.get("slots") or {}).values() if e
    ]
    try:
        return float(corridor.difficulty(props)["margin_m"])
    except Exception:  # noqa: BLE001 -- an unparsable row should not sink the table
        return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="", help="regex over results.csv `block`")
    args = ap.parse_args()

    print(f"{'block':22} {'envs':>4} {'epis':>5} {'margin':>7} {'arrived':>8} {'+-':>5} "
          f"{'crashed':>8} {'arr_med':>7} {'arr_p95':>7}")
    for r in rows(args.block):
        envs = float(r["envs"] or 0)
        pct = float(r["arrived_pct"] or 0)
        n_arr = float(r["arrivals_n"] or 0)
        episodes = int(round(n_arr / (pct / 100.0))) if pct > 0 else None  # unrecoverable at 0 arrivals
        half = 1.96 * math.sqrt(pct * (100 - pct) / max(episodes or 1, 1)) if pct > 0 else float("nan")
        print(f"{r['block']:22} {envs:4.0f} {('%d' % episodes) if episodes else 'n/a*':>5} "
              f"{margin(r['course']):7.2f} {pct:7.1f}% {half:5.1f} "
              f"{float(r['crashed_pct'] or 0):7.1f}% "
              f"{r['arrival_median_s'] or '-':>7} {r['arrival_p95_s'] or '-':>7}")
    print("\n* episode count is arrivals/percentage, so a 0.0% row cannot report its own resolution — "
          "read it from the card's own 'episodes' line before quoting a zero.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
