# Results

## Phase 0: environment and feasibility (2026-12-21)

Machine: RTX 3050 Laptop (4 GB), i5-12500H (16 threads), 15 GB RAM. PLAN.md assumed a 24 GB GPU.

Reproduce: `scripts/setup_env.sh`, then the scripts in `scripts/phase0/`.

### Simulator
| Check | Result |
|---|---|
| Headless EGL render, Shadow Hand, 224x224 | works, 513 frames/s |
| Physics, menagerie demo scene (hand + one loose object), 1 CPU thread, 2 ms step | 46k steps/s |
| Shadow Hand | 24 joints, 20 position actuators (matches PLAN.md) |
| MJX | not installed or tested yet; MuJoCo Warp is installed but not benchmarked (Phase 1) |

### Gate 0 table
Measured rows: 2 cameras at 224x224, 24-dim state, 20-dim action, bf16 autocast, random weights, no gradient checkpointing.
"Documented" rows are the projects' own requirements, NOT measured here.

| Model | Setup | Peak train VRAM | Step time | Inference VRAM / latency | Source |
|---|---|---|---|---|---|
| SmolVLA (450M) | LoRA r=16, batch 1, chunk 16 / 50 | 1.1 / 1.1 GB | 97 / 97 ms | 1.0 GB / 167 ms per chunk | measured |
| SmolVLA | action expert (100M trainable), batch 1, chunk 16 | 1.8 GB | 115 ms | same | measured |
| SmolVLA | action expert, batch 8, chunk 50 | 2.6 GB | 625 ms | same | measured |
| SmolVLA | full model, batch 1 and 4, chunk 50 | out of memory on 4 GB | - | same | measured |
| pi0 (3.2B used), 4-bit nf4 | LoRA r=16 on VLM and action expert, batch 1, chunk 16 | 2.9 GB | 1134 ms | 2.9 GB / 471 ms per chunk | measured |
| pi0-FAST (2.9B), 4-bit nf4 | LoRA r=16, batch 1, 256 action tokens | 3.3 GB | 1166 ms | 2.5 GB / 4.8 s per chunk | measured |
| pi0 / pi0-FAST, standard precision | LoRA | > 22.5 GB | - | > 8 GB / - | documented (openpi) |
| OpenVLA-OFT (7.5B) | LoRA, bf16 | 27 GB and up | - | 16-18 GB / - | documented |
| GR00T N1.7 (3.1B) | projector + action head | 40 GB minimum | - | 16 GB / - | documented |

pi0 rows: `scripts/phase0/vram_test_pi0_4bit.py`, peak reserved memory, random weights, gradient checkpointing on for
training. They show that the models fit and how fast they run, NOT that a 4-bit model learns the task. The action
expert gets LoRA rather than full training as PLAN.md asks. 256 tokens is LeRobot's maximum for pi0-FAST, so its
latency is a worst case; the real token count for 20-dim actions is not known yet. Stock LeRobot does not run with
4-bit weights: its dtype checks need patching (done in memory by the script).

At batch 1, one pass over the 180k depth-1 frames would take ~57 h for pi0 or pi0-FAST on this laptop.

Precision (SmolVLA action expert, batch 4, chunk 16): fp32 772 ms / 2.8 GB, fp32 with TF32 573 ms / 2.8 GB,
fp16 330 ms / 2.9 GB, **bf16 302 ms / 1.9 GB** (used everywhere). pi0 on 4 GB: int8 weights run out of memory, so does
LoRA without gradient checkpointing; LoRA at batch 2 fits (3.1 GB, 1975 ms = 988 ms per sample). pi0-FAST at batch 2
runs out of memory. Speed of int8 against nf4 was not measured (the smaller test model does not run in LeRobot).

### Integration
| Model | 20-dim action, 24-dim state | LeRobot can train it | Extra work |
|---|---|---|---|
| SmolVLA | yes, padded to 32 | yes | none |
| pi0, pi0-FAST | yes, padded to 32 | yes, also openpi | gated tokenizer google/paligemma-3b-pt-224 (manual approval); FAST token length for 20 dims not checked yet |
| GR00T N1.7 | yes, padded to 132 | yes, `groot` policy | gated backbone nvidia/Cosmos-Reason2-2B |
| OpenVLA-OFT | edit `prismatic/vla/constants.py` | no | RLDS dataset conversion; separate env (torch 2.2); training script has no 4-bit option |

### SmolVLA budget on this laptop
Assumes 3 s (60 frames) per face turn, 5 epochs, action expert at 78 ms per sample. Excludes data loading.

| Data | Frames | Time |
|---|---|---|
| Depth 1 only (3k episodes) | 180k | ~20 h |
| All depths in PLAN.md | ~4.0M | ~18 days |

### Findings that affect the plan
1. **`kociemba` length is not distance to solved.** 200 scrambles per depth; share of solutions longer than the
   scramble: 0% (depth 1), 4% (3), 22% (5), 50% (10), 64% (20). Worst depth-3 case: 11 moves.
2. **Three visible faces identify the state at shallow depth.** Ambiguous states: 0% up to 3 moves, 1.1% at 4,
   1.6% at 5. This assumes a perfect view of three faces with no finger occlusion.

### Versions
mujoco 4.2.0, mujoco-warp 4.2.0, warp-lang 1.20.1, datasets 5.2.0, torchcodec 0.17.0, pyarrow 27.0.0, torch 2.11.0+cu130, lerobot 0.7.1, transformers 5.22.2,
peft 0.22.0, bitsandbytes 0.51.0, gymnasium 1.4.0, kociemba 1.2.1, numpy 2.5.5, Python 3.12.

Read at commits: openpi 215abfb, Isaac-GR00T 83485ee, openvla-oft e4287e9, lerobot 7b8becc, mujoco_menagerie c78175e.

## Phase 1: environment (2026-12-21)

Run: `scripts/view.py` (live window), `scripts/record_replay.py`, `scripts/benchmark.py cpu|warp`, `pytest`.
If ROS is sourced in the shell, `unset PYTHONPATH` first.

- **Cube:** free body, 57 mm, 90 g. Differs from PLAN.md section 4: instead of six overlapping slabs with five locked,
  the cube is one box that splits into "turning layer + rest" when contact torque on a layer stays above the breakaway
  limit (0.03 Nm for 10 ms). Overlapping slabs would block a finger pushing the edge of a neighbouring layer.
  The physical constants in `configs/env.yaml` are estimates, not measurements of a real cube.
- **Distance to solved:** exact up to 6 quarter turns, kociemba beyond that (not shortest).
- **Hand:** fixed, palm up, wrist held still (assumption, config flags).
- **Tests:** 50 pass (18 moves and inverses, scramble + solve, physical turns match the logic, sticker positions,
  light and firm pushes, stability under random actions).

### Gate 1
| Item | Result |
|---|---|
| Open-loop finger turn, free cube | F turned 90 degrees in ~0.7 s by the little finger; no motor, 0.2 mm overlap, not dropped |
| How it was found | cross-entropy search (70 s), not hand-written; it replays one motion from one start pose |
| Camera frames at 224x224 | all six colours readable |
| CPU, full environment, 12 processes | 2,741 control steps/s |
| CPU, cube rules in Python vs C++, 1 process, GPU training running | 469 vs 957 control steps/s |
| CPU, cube rules in Python vs C++, 8 processes, GPU training running | 2,270 vs 4,786 control steps/s |
| GPU (MuJoCo Warp), raw physics without the split rule, 4096 worlds | 6,887 control steps/s, 2.5 GB of GPU memory left; first start compiles for ~200 s |
| MJX | not benchmarked: Warp ships with MuJoCo and avoids a multi-GB JAX install |

The live window was open during the benchmarks, so both numbers are slightly low.

Bugs found and fixed: hand was upside down at first (cube on the back of the hand); parked collision boxes hit the floor
when the cube tipped over. Both now have tests.

## Phase 2: RL expert

PPO on MuJoCo Warp, 2048 worlds. Attempt-by-attempt history: ISSUES_FACED.md 20 to 26.

| Stage | Result |
|---|---|
| (a) cube held, front face | **1000 of 1000 turns in CPU MuJoCo** (95% interval 99.6 to 100%), 0.78 s mean; at most 0.6 mm overlap and 23 N |
| (b) cube held, all faces | dropped: with the cube held, random finger motion never turned the back face, and top and bottom barely; with the free cube all 12 turns occurred |
| (c) free cube with soft support | skipped |
| (d) free cube, all turns, goal adoption | 19% after 16 minutes; eight turns at 0 to 3%, stopped |
| (e) free cube, backwards curriculum | 39% after 18 + 39 minutes, levelled off, stopped |
| (f) as (e), full-length practice starts | after 16 minutes: **64% on the Gate 2 test** (643 of 1000, 95% interval 61 to 67%); seven turns at 94 to 100%, U 66%, D' 19%, L, R, U' 0% |
| (g) as (f), plus imitation of the recorded motions | 60% on the Gate 2 test after 12 minutes, worse than (f), stopped |
| (h) as (g), ten times weaker imitation, from the (f) policy | **78% on the Gate 2 test** after 39 minutes (95% interval 75 to 81%): F, F', L', R', B, D, D' 96 to 100%, U 80%, B' 80%, U' 55%, L 29%, R 7%; paused |
| (i) as (h), nearest equivalent cube orientation, 85% of successes continue from the same pose, reward for a tidy cube | **84% on the Gate 2 test** (844 of 1000): F, F', L', R' 100%, D 99%, B, D', U 96%, B' 89%, U' 83%, **L 47%, R 6%**; stopped to record the dataset |

**The Gate 2 test here only covers first turns, from a fresh start.** Whole scrambles without resets, 78% policy, moves
picked by the solver from the exact cube state (`expert/solve.py`, 60 scrambles per depth, R, L and U' avoided):

| Scramble depth | Solved | Ended by drop | Ended by time limit |
|---|---|---|---|
| 1 | 82% | 5 | 6 |
| 3 | 8% | 29 | 26 |
| 5 | 0% | 41 | 19 |

After one turn the cube has rotated 54 degrees and moved 17 mm (medians); see ISSUES_FACED.md 28.

**Assisted full solves.** Same policy, but after every turn the simulator places the cube back neatly in the open hand
(colours unchanged, also after a drop). Turns are done by the fingers; holding the cube in place between turns is not.
100 scrambles per depth, R, L and U' replaced by opposite turns (`expert/solve.py --put-back`):

| Scramble depth | Solved | Median time | Turns tried per solve |
|---|---|---|---|
| 1 | 100 of 100 | 0.9 s | 1.5 |
| 3 | 100 of 100 | 4.2 s | 4.8 |
| 5 | 100 of 100 | 7.0 s | 7.2 |
| 10 | 100 of 100 | 23.8 s | 20.2 |
| 20 | 100 of 100 | 45.3 s | 38.3 |

The 95% interval for 100 of 100 is 96 to 100%. This is the expert with the exact cube state and a solver, not a VLA.

Stage (e), success per turn at the last reading (training worlds with normal starts and exploration noise; NOT the Gate 2 score):

| B | D | L' | R' | B' | F' | F | U | D' | U' | R | L |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 74% | 70% | 68% | 68% | 61% | 56% | 53% | 21% | 3% | 2% | 1% | 0% |

Other endings in stage (e): 4% wrong face, 6% dropped, 51% timeout.

## Phase 3: dataset, 1-move scrambles (2026-12-23)

**Assisted task: after every turn the simulator places the cube back neatly in the open hand, colours unchanged.** Policy:
stage (i). R and L are done as three opposite turns. One episode is one turn. Half of the solves have random pushes on
the fingers, with the correct action recorded. `data/record.py configs/record_d1.yaml`, 380 s for the training set.

| | Training | Validation |
|---|---|---|
| Solves (different seeds) | 3,000 | 150 |
| Episodes | 3,961 | 194 |
| Frames at 20 fps | 77,871 | 3,559 |
| Size | 3.5 GB | 161 MB |
| Turns that worked, no pushes | 98% | 100% |
| Turns that worked, with pushes | 96% | 96% |
| Recorded actions replayed: right face turned | 99 of 99 | 82 of 82 |

Each frame: two 224x224 pictures, 24 joint angles, 20 finger targets, the text "solve the cube". Turns in the training set:
R' 1009, L' 931, the other eight 233 to 279 each; R' and L' are more common because they also replace R and L.

**Can the turn be read from the pictures?** Comparing the first picture of each validation episode with 1,500 training
episodes (closest picture wins): side camera 194 of 194 right, both cameras 194 of 194, top camera alone 90% (it confuses
D and D').

**SmolVLA loads it.** Pretrained `lerobot/smolvla_base`, action expert trained (100M of 450M weights), bf16, batch 8, chunk
20, 100 steps: 0.79 s per step, 2.5 GB used by PyTorch, loss 2.58 to 1.12. One pass over the data is 9,734 steps, about 2.1 hours.
The other models have not been tried on this dataset yet.
