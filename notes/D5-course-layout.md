# D5 — participant course layout: front-end options and the shared risky piece

Decision taken: **participants get a drag-and-drop GUI with as much control as we can give them.**
This note works out what that actually costs, because the guide's §Step 7–8 assumed an organizer
stage and there isn't one: upstream MicroDuck **samples obstacle layouts in code at every reset**
(`isaaclab_tasks.contrib.microduck`, blog: "at each episode reset, the environment code
automatically samples a layout, shuffles the props, and varies their placement and rotation").
So *any* participant-authored course is new engineering on top of upstream. There is no
GUI→training handoff in the repo to configure.

## The part every option needs anyway (build this first)

A **course loader**: given a course spec, emit per-prop spawn configs at the participant's
transforms, with physics coming from the pinned SimReady asset (not from the participant's copy),
plus validation.

```
course.json  →  [ (usd_path, xyz, yaw, scale), ... ]  →  Isaac Lab spawners  →  env scene
```

Validation rules we control: prop must be in the curated set; must sit inside course bounds; must
not overlap the duck's start zone; duplicates collapsed; count capped (VRAM/runtime).

~200–350 lines of Python in a small `microduck-gym` task package that registers a task variant
wrapping `IsaacContrib-Velocity-Rough-MicroDuck`. **This is the risky piece, and all three
front-ends below feed it.** So it is built and proven first, independent of the GUI choice.

## Front-end options

| | A. Isaac Sim GUI (native) | B. Web course designer (2D top-down) | C. Both |
|---|---|---|---|
| What participants do | Open Isaac Sim, drag SimReady props from Content Browser into the RTX viewport, rotate, save stage | Open a browser page, drag prop icons onto a top-down grid, set heading, name the target obstacle | Isaac Sim path for confident users, web path for everyone |
| Handoff to training | Save `.usd`; our loader traverses `/World/Course`, reads each prim's `xformOp:*` + its source asset reference, reconstructs spawn list | The page writes `course.json` directly — the loader's native input | Loader must accept both (USD reader + JSON reader) |
| Non-technical usability | **Weak.** 3D editor in ~12 min: viewport camera, outliner, snap, save. TAs will be doing the dragging | **Strong.** Point, drag, drop, done. No install, no 3D literacy | Fine |
| Cost on station GPU | **High.** Needs the Isaac Sim app (RTX viewport) alive on the same GPU that then trains (risk R2) | **Zero.** Runs in a browser on any laptop; one shared pod + Ingress for the whole class | High for the A users |
| Fits K8s production | Needs GUI streaming (WebRTC) per station — one stream per participant, 1 GPU each | One stateless pod for the whole cohort, Ingress-routed like TensorBoard | Mixed |
| Control given | Maximum (any asset, any pose, any scene edit) | High within the curated prop set (position, heading, scale, target choice) | Maximum available to whoever wants it |
| Build cost | Loader + USD reader + a template stage + a tested "save" path + GUI-on-this-box proof (P1 unproven) | Loader + ~200 lines HTML/JS + one small FastAPI pod + Ingress | Both |
| Failure modes to watch | Isaac Sim GUI may not start over local X on a VMware-passthrough DC card (P1 will tell us); stage may save with lights/cameras/duck mixed in, which the loader must strip; per-station GUI doubles VRAM | Looks less "serious" to experts; participants may want props outside the curated set | Scope creep |

## Recommendation

**Build the loader now; make the front-end B for the timed lab, with A as an optional power-user
path (C) only if P1 proves the GUI runs on this box without stealing the GPU from training.**

Reason: the agenda's layout slot is **12 minutes (8–20 min)**. Isaac Sim's editor is not learnable
in 12 minutes for a non-technical participant, and the event guide explicitly staffs 1 TA per 6
participants for "Isaac Sim / terminal troubleshooting" — a native-Isaac-Sim layout block would
spend that entire TA budget and still miss the 20:00 training start. Option B keeps the promise
("you control the course") while removing both the 3D-editor learning curve and the GPU contention,
and it degrades gracefully: the course is a JSON file a TA can fix by hand.

## What the source actually gives us (read after this note was first written)

Reading `isaaclab_tasks/contrib/microduck_obstacle/` changed the cost estimate **down** — upstream
already built the hard parts:

1. **`spawn_fixed_prop`** (`obstacle_avoidance_env_cfg.py:86`) — a `@sim_utils.clone` spawner that
   takes a public SimReady USD, strips its rigid/mass props, verifies collision geometry exists
   (it raises `No enabled collision geometry` otherwise) and re-applies a **kinematic** rigid body.
   So props are immovable course geometry: cheap, deterministic, and it means participants cannot
   build a course the duck can knock over. Import it; do not rewrite it.
2. **`SIMREADY_ASSET_ROOT = <ISAACLAB_ROOT>/assets/simready`** — the download target the blog's
   `hf download --local-dir ./assets/simready` already satisfies, with the concrete file layout
   `box_cardboard_a01/simready_usd/sm_box_cardboard_a01_01.usd`.
3. **The scene has 8 named obstacle slots** (`crate`, `low_block`, `cylinder`, `thin_post`,
   `tall_box`, `obstacle`, `wall_left`, `wall_right`), each a `RigidObjectCfg`, positioned at reset
   by the event term `reset_obstacle_field(env, env_ids, jitter, layout, layout_weights,
   spacing_scale, shuffle_groups)` over `OBSTACLE_CELLS`.

So a participant course is **not** a new scene type. It is: pick a prop per slot from the curated
set, and replace `reset_obstacle_field` with a fixed-pose term that writes the participant's
(x, y, yaw) instead of sampling a layout family. Call it `reset_course_from_spec`. Est. ~120 lines.

### Consequence for D2 (walker warm-start)

The props belong to the **obstacle-avoidance** scene; the walker warm-start task
(`IsaacContrib-Velocity-Rough-MicroDuck`) has **procedural terrain and no props**. So the lab task is
ours to compose: a registered variant of the walker task whose scene gains the 8 slot
`RigidObjectCfg`s and whose reset uses `reset_course_from_spec`.

Two sub-choices, to settle empirically in P2b rather than on paper:

| | anchor scene | pros | cons |
|---|---|---|---|
| **(i) flat + props** | `Velocity-Flat` + 8 prop slots | cleanest physics; the props *are* the obstacle; cheapest; props sit at z=0 by construction | abandons the procedural rough terrain the walker was trained on |
| **(ii) rough + props** | `Velocity-Rough` (`MicroDuckTerrainImporter`) + 8 prop slots | keeps rough-terrain warm start closest to upstream | props must be grounded onto sampled terrain per reset; more physics cost; more failure modes |

Start with **(i)**; escalate to (ii) only if (i) is too easy for the duck to beat without learning.

### Reward: the part nobody has solved for us

"At least one team demonstrates measurable improvement on its target obstacle" needs a metric that
currently does not exist in either task. Existing rewards are terrain/command-tracking (walker) and
goal-progress/clearance (nav, frozen-walker). Plan: add a logged-only course metric — progress past
the target obstacle's line, falls, and success rate — so improvement is a number in TensorBoard and
not a vibe from the play viewer. Logged-only keeps the training signal identical to upstream, so the
warm start stays comparable to NVIDIA's reference behaviour.

## Evidence still needed before this is final

1. **P1:** does the Isaac Sim GUI actually start in this container on this VM (local X `:0`,
   VMware passthrough, DC-96Q card)? If it does not, option A is dead on arrival and C is moot.
2. **P1/P3:** measured VRAM and wall-clock of *GUI + 4,096-env training concurrently* (risk R2).
   If the GUI forces 4,096 → 2,048, option A costs participants training throughput, which is the
   one thing the lab is short of.
3. **P2b:** loader proof that a hand-written course actually changes duck behaviour (a prop dead
   ahead, same seed, props present vs absent) — if this does not show an effect, no front-end saves us.
