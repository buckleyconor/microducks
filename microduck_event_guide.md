# MicroDuck Obstacle Course RL Lab — 60-Minute Event Guide

## Overview
A hands-on lab where participants lay out an obstacle course in NVIDIA Isaac Sim,
then warm-start fine-tune a pretrained MicroDuck locomotion policy to tackle a
specific obstacle on their course, and finally validate the result in the Isaac
Lab play viewer.

**Core principle:** This is a warm-start fine-tuning lab, not a from-scratch
training lab. Participants refine an existing gait. They do not teach a duck to
walk from zero in one hour.

## Feasibility Summary
| Question | Answer |
|---|---|
| Train a MicroDuck skill from scratch in 60 min? | No. Full locomotion convergence takes far longer. |
| Fine-tune a pretrained checkpoint on a specific skill in 60 min? | Yes, with a timeboxed warm-start PPO run (~15–18 min training). |
| Lay out an obstacle course in Isaac Sim in 60 min? | Yes. Drag-and-place of pre-downloaded SimReady USD assets. |
| One Isaac Sim instance per participant on GB10? | Yes, if one GB10 workstation per participant or per small team. |

## Pre-Load Checklist (must be complete before the clock starts)
1. Isaac Sim built and verified on each GB10 (source build, Arm64).
2. Isaac Lab installed and MicroDuck tasks registered.
3. Pretrained MicroDuck walking policy checkpoint available locally.
4. Starter obstacle-course stage with MicroDuck placed and actuated.
5. Curated SimReady USD asset library pre-downloaded (ramps, steps, blocks, gaps).
6. Warm-start fine-tuning script with reward function tuned for the target skill.
7. TensorBoard and the Isaac Lab play viewer verified on each machine.
8. Fallback recordings: one fine-tuning run video and one validation video.

## 60-Minute Agenda
| Time | Segment | Participants do | Pre-built / pre-loaded |
|---|---|---|---|
| 0–8 min | Orientation & checkpoint handoff | Confirm Isaac Sim loads starter stage; confirm checkpoint path. | Starter stage, checkpoint, terminal commands. |
| 8–20 min | Obstacle course layout | Drag SimReady assets into stage; place one target obstacle. | Asset library, example placements, MicroDuck in scene. |
| 20–40 min | Warm-start fine-tuning | Launch pre-configured warm-start PPO; watch reward/episode curves. | Training script, reward config, checkpoint, 512–1024 envs. |
| 40–52 min | Validation & playback | Load new checkpoint in play viewer; watch duck attempt course; record outcome. | `isaaclab play` command with viz. |
| 52–58 min | Optional fast iteration | Adjust one variable and re-run a very short fine-tune. | Second checkpoint slot / rapid re-run script. |
| 58–60 min | Wrap-up & comparison | Show duck runs; connect to full production pipeline. | None. |

## Roles & Facilities
- **Instructor:** runs orientation, monitors training curves, drives wrap-up.
- **TA(s):** one per ~6 participants for Isaac Sim / terminal troubleshooting.
- **Per station:** one GB10 workstation, display, keyboard/mouse, network access.
- **Shared:** projector for instructor screen, asset server or USB with asset pack.

## Success Criteria
- Every participant produces a fine-tuned checkpoint.
- Every participant validates a policy in the play viewer.
- Every participant can explain the pipeline: layout → fine-tune → validate.
- At least one team demonstrates measurable improvement on its target obstacle.

## Contingencies
- **Isaac Sim fails to launch:** participant uses pre-recorded fine-tuning and
  validation videos; still completes layout and analysis.
- **Training run does not converge:** revert to pretrained checkpoint for
  validation; discuss why the run fell short.
- **Time overrun in layout:** pre-place a minimal course so fine-tuning can start
  on schedule.

## Expectation Setting (say this explicitly at 0–8 min)
- Your duck will *improve* at the targeted skill, not become a perfect walker.
- We are running 512–1024 parallel environments on GB10, not the 4,096 used in
  NVIDIA's reference workstation run.
- A short warm-start run is a realistic slice of the production pipeline, not the
  whole pipeline.