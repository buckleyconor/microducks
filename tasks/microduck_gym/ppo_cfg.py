"""The corridor task's PPO runner config, with the fine-tune's hyperparameters behind env knobs.

Why this file exists: the task used to point straight at upstream's runner cfg, whose algorithm block is
written for *pool pre-training* — `entropy_coef=0.0`, `learning_rate=3e-4` fixed, `desired_kl=None`. That
combination is a fine-tune with no exploration pressure, no KL brake and a full-size step, applied while
2,048 envs all look at the same authored lane. Measured on the first fine-tune (300 iterations, one
participant course): policy `mean_std` 0.30 -> 0.22, `Episode_Reward/goal_arrival` 0.0000 in all 300
iterations, `time_out` terminations 32% -> 99%, and `progress` peaking mid-run then decaying — the
fine-tune getting worse on purpose, faster than it could get better.

Defaults are untouched: with no knobs set, the algorithm block this resolves is upstream's verbatim, so
every checkpoint trained before tonight stays reproducible.

Two things that would have been silent failures, both found by testing rather than reading:

* `algorithm` is **not** readable off the upstream class. `@configclass` turns class attributes into
  instance state, so `MicroDuckObstacleAvoidancePPORunnerCfg.algorithm` raises AttributeError while
  `MicroDuckObstacleAvoidancePPORunnerCfg().algorithm` works — the upstream file itself reaches for
  `MicroDuckPPORunnerCfg().algorithm.replace(...)`, and this file copies that habit rather than the
  class-attribute guess that failed the first smoke run here.
* The print reports the values read back off a built instance, not the values requested. "Forwarding a
  knob and believing a knob are different acts"; a configclass that quietly ignored the override would
  otherwise have printed a success line.
"""

import os

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.microduck_obstacle.agents.rsl_rl_ppo_cfg import (
    MicroDuckObstacleAvoidancePPORunnerCfg as _Upstream,
)


def _knob(name):
    raw = os.environ.get(f"CORRIDOR_PPO_{name}", "")
    return None if raw.strip() == "" else float(raw)


_OVERRIDES = {}
for _name, _field in (("ENTROPY", "entropy_coef"), ("LR", "learning_rate"), ("KL", "desired_kl")):
    _val = _knob(_name)
    if _val is not None:
        _OVERRIDES[_field] = _val


@configclass
class MicroDuckCorridorPPORunnerCfg(_Upstream):
    """Upstream's runner cfg with `algorithm` replaced by exactly what was asked for (or its own)."""

    algorithm = _Upstream().algorithm.replace(**_OVERRIDES)


_APPLIED = MicroDuckCorridorPPORunnerCfg().algorithm
print(
    "[corridor] ppo runner: "
    + (", ".join(f"{k}={v}" for k, v in sorted(_OVERRIDES.items())) if _OVERRIDES
       else "no overrides (upstream: entropy_coef=0.0, lr=3e-4, desired_kl=None)")
    + f" -> applied entropy={_APPLIED.entropy_coef} lr={_APPLIED.learning_rate} "
    f"desired_kl={_APPLIED.desired_kl} gamma={_APPLIED.gamma}",
    flush=True,
)
