#!/usr/bin/env python3
"""Print the corridor progress reward for three robot positions: start, middle, finish.

Lives as a file, not as a heredoc inside corridor-check.sh, because that check runs through
`kubectl exec -- bash -lc "..."` and a python snippet nested two quote levels deep fails as an empty
string with the traceback swallowed. Files do not have that problem, and scripts/ is hostPath-mounted
into the pod, so this is importable there without any copying.

Exit code 0 only when the three values are 0.00 / 0.50 / 1.00, which is the difference between a
progress term that measures metres down the lane and one that measures something else entirely.
"""

import sys
import types

import torch

import microduck_gym.corridor_env as ce


class Scene(dict):
    """The real scene is indexable by entity name AND attribute-bearing for env_origins.

    A plain dict would let this pass a test the real environment would fail, which is exactly the
    wrong direction for a stub to err in.
    """

    def __init__(self, items, origins):
        super().__init__(items)
        self.env_origins = origins


def main() -> int:
    positions = torch.tensor([[-2.5, 0.0, 0.0], [0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    robot = types.SimpleNamespace(
        data=types.SimpleNamespace(root_link_pos_w=types.SimpleNamespace(torch=positions))
    )
    env = types.SimpleNamespace(scene=Scene({"robot": robot}, torch.zeros(3, 3)))
    values = [float(v) for v in ce.corridor_progress(env).tolist()]
    print(" ".join(f"{v:.2f}" for v in values))
    want = [0.0, 0.5, 1.0]
    ok = all(abs(a - b) < 1e-6 for a, b in zip(values, want))
    if not ok:
        print(f"want 0.00 0.50 1.00 -- progress is not metres down the lane", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
