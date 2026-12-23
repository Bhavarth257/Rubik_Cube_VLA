# Rubik's cube with a Shadow Hand and VLA models

This project teaches a simulated five-finger robot hand to solve a Rubik's cube in MuJoCo from two camera images and
its own joint angles. A reinforcement learning policy first learns to turn single faces. Its recorded solves then train
several vision-language-action (VLA) models (SmolVLA, pi0, pi0-FAST, OpenVLA-OFT and GR00T), which get compared on how
many moves deep a scramble they can solve and how they fail. So far the hand can turn 8 of the 12 face directions at
least some of the time. No VLA model has been trained yet.

![A finger turning the front face of a free cube](assets/finger_turn.png)

*The little finger turns the front face of a cube lying loose in the palm, seen from the side and from above. No motor
drives the cube.*

## Progress (23 December 2026)

| Phase | Status |
|---|---|
| 0. Check which models fit on which GPU | Done |
| 1. Hand, cube, cameras, tests | Done |
| 2. RL policy that can turn any face | 84% per turn from a fresh start; several turns in a row do not work yet |
| 3. Record the dataset | 1-move scrambles done (3,000 solves), with the cube placed back after each turn |
| 4. Train and evaluate the VLA models | Not started |
| 5. Sort and count the failures | Not started |
| 6. Quantization: bf16, int8, nf4 (optional) | Not started |

With the cube held in place, the policy turned the front face 1000 times out of 1000 in CPU MuJoCo, in 0.78 s on
average. With the cube loose in the palm, 1000 random turns in CPU MuJoCo gave:

| F | F' | L' | R' | D | B | D' | U | B' | U' | L | R | Overall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100% | 100% | 100% | 100% | 99% | 96% | 96% | 96% | 89% | 83% | 47% | 6% | 84% |

L and R are done as three opposite turns. After a turn the cube lies crooked in the hand and the next turn usually fails,
so for now the simulator places the cube back after every turn. With that help an earlier version of the policy (78%)
solved 100 of 100 scrambles of 20 moves.

[RESULTS.md](RESULTS.md) has all measurements. [ISSUES_FACED.md](ISSUES_FACED.md) lists what went wrong and how it was
fixed.

## How it works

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

Everything up to Gate 2 is built. The rest is planned.

### Hand and cube

The hand is the Shadow Hand from MuJoCo Menagerie: 24 joints, 20 position actuators, fixed palm up, wrist held still.
Physics runs at 500 Hz and control at 20 Hz. Two 224x224 cameras look at the cube from above and from the side. The
cube is 57 mm and 90 g. Its friction and stiffness are estimates; nobody measured a real cube.

Simulating 26 separate cube pieces is slow and unstable, so the cube is one solid box that splits only while a face
turns:

```mermaid
flowchart LR
    A["Aligned<br/>one solid box"] -->|"finger torque above 0.03 Nm<br/>for 10 ms"| B["Turning<br/>one layer on a hinge,<br/>two layers as the core"]
    B -->|"within 10 degrees of a<br/>quarter turn, and slow"| C["Snap<br/>update the 54 stickers"]
    C --> A
    B -->|"not turned, no push<br/>for 0.1 s"| A
```

The rules are written in C++ for the CPU (`envs/cube_rules.cpp`) and in batched PyTorch for GPU training
(`envs/warp_env.py`).

### RL policy

PPO trains one policy in 2048 parallel simulations. The policy reads 107 numbers from the simulator (joint angles and
speeds, cube pose, fingertip positions, the turning layer, the goal, current targets) and outputs 18 changes to the
finger and thumb targets. The goal is one of 12 quarter turns. The reward pays for turning the goal face and finishing
the turn, and takes away for wrong faces, drops and jerky motion. Actor and critic are separate networks with hidden
layers of 512, 256 and 128.

Some turns almost never happen by chance, so at first the policy had nothing to learn from. Now random finger motion
runs until every turn has happened a few times, and half of the practice attempts start shortly before one of those
turns finishes. The start moves earlier as the policy improves. Only attempts from the normal start count as success.

### VLA models

Every model gets the same two images, 24 joint angles and the text "solve the cube", and outputs 20 joint targets for
several steps ahead. They never see the cube state and get no help from a solver.

| Model | Size | Training plan | GPU memory for training |
|---|---|---|---|
| SmolVLA | 450M | LoRA or action expert only | 1.1 to 2.6 GB (measured) |
| pi0 | 3.2B | LoRA | 2.9 GB in 4-bit (measured), over 22.5 GB normally |
| pi0-FAST | 2.9B | LoRA | 3.3 GB in 4-bit (measured), over 22.5 GB normally |
| OpenVLA-OFT | 7.5B | LoRA, continuous action head | 27 GB or more |
| GR00T N1.7 | 3.1B | Projector and action head | 40 GB or more |

The measured values are training steps on a 4 GB RTX 3050 laptop with random weights. They show what fits in memory.
Whether a 4-bit pi0 learns the task is untested. The other values come from each project's documentation.

## Tools

- MuJoCo 4.2 for CPU physics, rendering, scoring and recording
- MuJoCo Warp 4.2 for GPU physics during RL training
- PyTorch 2.11 for PPO and the VLA models
- LeRobot 0.7.1 for the dataset and for training SmolVLA, pi0, pi0-FAST and GR00T
- OpenVLA-OFT's own code, in a separate environment, because LeRobot cannot train that model
- bitsandbytes and PEFT for 4-bit weights and LoRA
- kociemba for solving scrambles, plus an exact search for anything up to 6 turns
- Gymnasium for the environment interface

## Setup

You need Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), `git` and `g++`. The Python packages take several GB.
Developed on Ubuntu 22.04 with Python 3.12, an RTX 3050 Laptop (4 GB) and 15 GB of RAM.

```bash
scripts/setup_env.sh              # Python environment, Shadow Hand model, C++ cube rules
unset PYTHONPATH                  # only if ROS is sourced in this shell
.venv/bin/python -m pytest -q     # 50 tests
```

## Usage

Run everything from the repository root. Trained policies are not in git.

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

`ppo_a_weld_F.yaml` trains from scratch and passed 95% after about 6 minutes on the laptop. It keeps going for up to 60
minutes, so stop it with Ctrl+C when it is good enough. Most other configs continue from an earlier checkpoint (the
`resume:` line). Run one GPU job at a time, because two do not fit in 4 GB.

## Files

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

`runs/`, `datasets/` and `third_party/` are not in git.

## Next

1. Finish the RL policy and score it on 1000 random turns. If it only reaches 80% with the cube held in place, the
   project continues that way and says so in every result.
2. Record scrambled cubes being solved, 3,000 episodes each for 1, 3 and 5 moves, 2,000 for 10 and 1,000 for 20. Some
   actions get disturbed on purpose so the models also see recoveries.
3. Train every model on the same data and test them on the same scrambles, 100 per depth and 50 at depth 20.
4. Sort the failures into wrong move, stall, partial turn, undo loop, drop, missed contact and out of time.

Two things are still undecided: which GPU to use for OpenVLA-OFT, GR00T and pi0 without 4-bit weights, and access to the gated
Hugging Face models `google/paligemma-3b-pt-224` (pi0) and `nvidia/Cosmos-Reason2-2B` (GR00T).

A full 20-move scramble may stay near 0% for every model, which is why the tests start at one move.
