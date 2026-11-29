"""Registration shim: makes `isaaclab train --task IsaacContrib-Corridor-MicroDuck` work with
nothing installed and the upstream tree untouched.

Python imports `sitecustomize` at interpreter start when it is on sys.path, so exporting
`PYTHONPATH=/data/lab-tasks` is the whole integration. What it may NOT do at that moment is import
isaaclab: the Isaac Lab CLI starts the Kit application first and only then resolves the task, and an
app that is not up yet turns a config import into a native crash. So this file registers the id with
string entry points and nothing else -- gymnasium resolves those inside `gym.make`, by which time
the app is running and our real module imports normally.

`corridor_env.register()` holds the same registration for anyone who imports the package directly.
Both are idempotent, so the duplication is a stale-copy risk rather than a double-registration one.
"""

import gymnasium as _gym

_CORRIDOR = "IsaacContrib-Corridor-MicroDuck"

if _CORRIDOR not in _gym.registry:
    _gym.register(
        id=_CORRIDOR,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "microduck_gym.corridor_env:MicroDuckCorridorEnvCfg",
            "rsl_rl_cfg_entry_point": (
                # Ours, not upstream's: the corridor's fine-tune needs hyperparameters the pre-training cfg
                # hard-codes (entropy 0.0, lr 3e-4, no KL brake). See microduck_gym/ppo_cfg.py -- with no
                # CORRIDOR_PPO_* set it resolves to upstream's algorithm block verbatim.
                "microduck_gym.ppo_cfg:MicroDuckCorridorPPORunnerCfg"
            ),
        },
    )
