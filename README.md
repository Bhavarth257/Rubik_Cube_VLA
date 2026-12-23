# Rubik's cube solving with a Shadow Hand: comparing VLA models in MuJoCo

A simulated five-finger robot hand solves a scrambled Rubik's cube using only camera images and its own joint angles.
Several Vision-Language-Action (VLA) models are trained on the same data and compared: how often each one solves the
cube at each scramble depth, and how it fails when it does not.

![A finger turning the front face of a free cube](assets/finger_turn.png)

*The little finger turns the front face of a cube that lies free in the palm. Each moment is shown from the side and
top cameras. The turn comes from finger contact only; no motor drives the cube.*

## Status

Last updated 23 December 2026. **Phase 2 of 6 is in progress. No VLA model has been trained yet.**

| Phase | What it delivers | Status |
|---|---|---|
| 0. Feasibility | Which models fit on which GPU, how fast they run | Done |
| 1. Environment | Hand, cube, cameras, tests, speed benchmarks | Done |
| 2. RL expert | A policy that performs any of the 12 quarter turns | **In progress**: 39% per turn in training, 80% needed |
| 3. Dataset | Recorded expert solves in LeRobot format | Not started |
| 4. VLA training and evaluation | Success rate per model and scramble depth | Not started |
| 5. Failure analysis | Why each model fails | Not started |
| 6. Quantization (optional) | bf16, int8 and nf4 on the best one or two models | Not started |

Each phase ends with a gate: the numbers are reported and reviewed before the next phase starts.

## How it works

There are two learners. A **teacher** (the RL expert) sees the exact simulator state and learns to turn single faces.
A **student** (each VLA model) sees only images and joint angles and learns to solve the whole cube by imitating the
teacher.

```mermaid
flowchart TD
    A["MuJoCo Warp on GPU<br/>2048 hands and cubes in parallel"] -->|"exact state, reward"| B["RL expert, PPO<br/>goal: turn one face by 90 degrees"]
    B -->|"trained policy"| C["Gate 2: 1000 random turns<br/>scored in CPU MuJoCo"]
    D["Solver<br/>scramble to list of turns"] --> E["Record solves in CPU MuJoCo<br/>2 cameras, joint angles, actions"]
    C -->|"80% or better"| E
    E --> F["One LeRobot dataset<br/>shared by all models"]
    F --> G["SmolVLA"]
    F --> H["pi0 and pi0-FAST"]
    F --> I["OpenVLA-OFT"]
    F --> J["GR00T N1.x"]
    G --> K["Same evaluation for all<br/>images and joint angles only, no solver"]
    H --> K
    I --> K
    J --> K
    K --> L["Success per scramble depth<br/>and failure analysis"]
```

Everything up to Gate 2 exists. The rest is the plan.

### Simulation: hand and cube

- **Hand:** the Shadow Hand from MuJoCo Menagerie, 24 joints and 20 position actuators. It is fixed, palm up, with the
  wrist held still. This setup is an assumption and can be changed in `configs/env.yaml`.
- **Timing:** physics at 500 Hz, control at 20 Hz (25 physics steps per action).
- **Cameras:** one from above, one from the side, 224x224 each.
- **Cube:** 57 mm, 90 g, free in the palm. Its physical constants are estimates, not measurements of a real cube.

A real cube has 26 moving pieces, which is slow and unstable to simulate. Here the cube is one solid box that splits
only while a face turns:

```mermaid
flowchart LR
    A["Aligned<br/>one solid box"] -->|"finger torque above 0.03 Nm<br/>for 10 ms"| B["Turning<br/>one layer on a hinge,<br/>two layers as the core"]
    B -->|"within 10 degrees of a<br/>quarter turn, and slow"| C["Snap<br/>update the 54 stickers"]
    C --> A
    B -->|"not turned, no push<br/>for 0.1 s"| A
```

These rules exist twice: in C++ for CPU MuJoCo (`envs/cube_rules.cpp`) and in batched PyTorch for GPU training
(`envs/warp_env.py`).

### Teacher: the RL expert

| Part | Choice |
|---|---|
| Algorithm | PPO, 2048 parallel worlds |
| Network | Separate actor and critic, 3 hidden layers each (512, 256, 128) |
| Input (107 numbers) | Joint angles and speeds, cube pose, fingertip positions, state of the turning layer, goal, current targets |
| Goal | One of 12 quarter turns: six faces, clockwise or counter-clockwise |
| Output (18 numbers) | Changes to the finger and thumb targets |
| Reward | Progress of the goal face, bonus for finishing; penalties for wrong face, drop and jerky motion |

Most turns almost never happen by chance, so the policy gets no reward to learn from. The current training therefore
uses a **backwards curriculum**: random finger motion is run until each turn has happened a few times, and half of the
practice attempts start just before one of those turns completes. The start moves earlier as the policy improves, until
it is the normal starting position. Success is counted only on normal starts.

### Students: the VLA models

All models get the same input (2 images, 24 joint angles, the text "solve the cube") and produce the same output (20
joint targets, several steps at a time). They never see the cube state, and no solver runs at test time.

| Model | Size | Planned training | Memory needed for training | Fits the 4 GB laptop? |
|---|---|---|---|---|
| SmolVLA | 450M | Action expert or LoRA | 1.1 to 2.6 GB, measured | Yes, but not full training |
| pi0 | 3.2B | LoRA | 2.9 GB in 4-bit, measured; over 22.5 GB in standard precision, documented | Only in 4-bit, and slow |
| pi0-FAST | 2.9B | LoRA | 3.3 GB in 4-bit, measured; over 22.5 GB in standard precision, documented | Only in 4-bit, and slow |
| OpenVLA-OFT | 7.5B | LoRA, continuous action head | 27 GB and up, documented | No |
| GR00T N1.7 | 3.1B | Projector and action head | 40 GB and up, documented | No |

"Measured" means one training step on this laptop with random weights. It shows that the model fits, not that a 4-bit
model learns the task.

## Tools

| Tool | Used for |
|---|---|
| MuJoCo 4.2 | CPU physics, rendering, final scoring, recording data |
| MuJoCo Warp 4.2 | GPU physics for RL training |
| PyTorch 2.11 (CUDA 13) | PPO, batched cube rules, VLA training |
| C++ (g++) | Cube rules on the CPU, about 2x faster than the Python version |
| Gymnasium | Environment interface |
| kociemba, plus an exact search up to 6 turns | Solving scrambles for the recorded demonstrations |
| LeRobot 0.7.1 | Dataset format; training SmolVLA, pi0, pi0-FAST and GR00T |
| bitsandbytes, PEFT | 4-bit weights and LoRA |
| OpenVLA-OFT's own code | LeRobot cannot train this model; it needs a separate environment |

Development machine: RTX 3050 Laptop (4 GB), i5-12500H, 15 GB RAM, Ubuntu 22.04, Python 3.12.

## Results so far

Full tables are in [RESULTS.md](RESULTS.md). Every problem and its fix is in [ISSUES_FACED.md](ISSUES_FACED.md).

**Environment (Phase 1).** 50 tests pass. A finger turns a face of the free cube with 0.2 mm of overlap and no motor.
All six colours are readable at 224x224.

**Expert, cube held in place, front face only (Phase 2a).** 1000 of 1000 turns succeed in CPU MuJoCo, 0.78 s on average.

**Expert, free cube, all 12 turns (Phase 2, unfinished).** Success per turn at the end of the last training run:

| B | D | L' | R' | B' | F' | F | U | D' | U' | R | L | Overall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 74% | 70% | 68% | 68% | 61% | 56% | 53% | 21% | 3% | 2% | 1% | 0% | **39%** |

These are training numbers from the GPU simulator, not the Gate 2 score. The last four turns are slower motions, and
most of their practice examples were missing the beginning. The next run uses full-length examples and more of them.

## Setup

Needs Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), `git` and `g++`. The Python packages take several GB.

```bash
scripts/setup_env.sh              # Python environment, Shadow Hand model, C++ cube rules
unset PYTHONPATH                  # only if ROS is sourced in this shell
.venv/bin/python -m pytest -q     # 50 tests
```

## Usage

Run everything from the repository root. Trained policies are not in git; they are written to `runs/`.

```bash
# Live window: the recorded finger turn. --demo turns shows every face, driven by a motor as a joint test
.venv/bin/python scripts/view.py

# Train the expert, then follow it in numbers or in a live window (use a second terminal)
mkdir -p runs/phase2
.venv/bin/python expert/train_ppo.py configs/ppo_a_weld_F.yaml --seed 0 > runs/phase2/a_weld_F.out
watch -n 30 expert/progress.sh a_weld_F 10
.venv/bin/python expert/watch.py runs/phase2/a_weld_F_s0

# Score a policy on 1000 random turns in CPU MuJoCo, and record a video of it
.venv/bin/python expert/eval_expert.py runs/phase2/a_weld_F_s0/latest.pt --n 1000
.venv/bin/python expert/record.py runs/phase2/a_weld_F_s0/latest.pt F "F'"

# Simulation speed
.venv/bin/python scripts/benchmark.py cpu
```

`ppo_a_weld_F.yaml` trains from scratch and passed 95% in about 6 minutes on the laptop. It runs for up to 60 minutes;
stop it with Ctrl+C once it is good enough. Most other configs continue from an earlier run's checkpoint
(the `resume:` line). Run one GPU job at a time: two training jobs do not fit in 4 GB.

## Repository

```
configs/        env.yaml (hand, cube, timing) and one file per training run
envs/
  cube_model.py     cube logic, solver, MuJoCo model, wrapper around the C++ rules
  cube_rules.cpp    split and snap rules, compiled on first use
  hand_cube_env.py  Gymnasium environment: hand, cube, cameras (CPU)
  warp_env.py       parallel GPU environment, rewards, backwards curriculum
  turn_task.py      the expert's inputs, actions and goals
expert/         PPO training, live window, scoring, video recording
scripts/        setup, live window, benchmarks, phase 0 memory tests
tests/          cube logic and physics tests
assets/         recorded finger turn
PLAN.md         full plan, gates and evaluation protocol
RESULTS.md      all measurements and library versions
ISSUES_FACED.md problems, attempts and solutions
```

Not in git: `runs/` (checkpoints, logs, videos), `datasets/`, `third_party/`. Folders for data recording, VLA training
and evaluation will be added in phases 3 to 5.

## What comes next

1. **Finish the expert.** Continue training with full-length practice examples, then score it on 1000 random turns.
   If only the held cube reaches 80%, the project continues with the held cube and says so in every result.
2. **Record the dataset.** Scramble, solve, and let the expert carry out each turn while both cameras record. Some
   actions are disturbed on purpose so that the models also see recoveries. Starting sizes are 3,000 episodes each for
   scramble depths 1, 3 and 5, then 2,000 for depth 10 and 1,000 for depth 20.
3. **Train and compare the models,** one depth at a time (1, 3, 5, 10, 20), with the same data, budget and test
   scrambles: 100 test episodes per depth, 50 at depth 20.
4. **Label the failures:** wrong move, stall, partial turn, undo loop, drop, missed contact, or out of time.

**Open decisions**
- Which GPU to use for OpenVLA-OFT and GR00T, and for pi0 in standard precision. The plan assumed 24 GB, which is not
  enough for OpenVLA-OFT or GR00T.
- Access to two gated Hugging Face models: `google/paligemma-3b-pt-224` (pi0) and `nvidia/Cosmos-Reason2-2B` (GR00T).

**Expectation:** solving a full 20-move scramble may stay near 0% for every model. The comparison is designed around
shallow scrambles for that reason.
