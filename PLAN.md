# Rubik's Cube Solving with a Shadow Hand: VLA Model Comparison in MuJoCo

Handoff plan for Claude Code. Work phase by phase. Stop at every GATE, report the numbers, and wait for a go-ahead before continuing.

## 1. Goal

Train several Vision-Language-Action (VLA) models to solve a scrambled 3x3 Rubik's cube end-to-end with a simulated Shadow Hand, then compare them on success rate per scramble depth and on how they fail.

Fixed decisions (do not revisit without asking):

| Item | Decision |
|---|---|
| Simulator | MuJoCo, Shadow Hand from `mujoco_menagerie/shadow_hand`, custom articulated cube |
| Task | End-to-end. The VLA sees camera images + joint state and outputs joint targets. No external solver at test time. |
| Models | OpenVLA(-OFT), pi0 and pi0-FAST, SmolVLA, GR00T N1.x. All of them. |
| Demo source | State-based RL expert policy, rollouts recorded as VLA training data |
| Curriculum | Scramble depth 1, 3, 5, 10, then full (20) |
| Metrics | Success rate per scramble depth, failure analysis |
| Optional last stage | Quantization (bf16 vs int8 vs nf4) on the best one or two models |
| Hardware | One GPU, 24 GB VRAM or less. Fine-tune with LoRA/QLoRA unless the model is small. |

Assumptions (the user has not confirmed these; make them config flags and say so in the first report):
- Hand base is fixed, palm up, cube starts resting in the palm. Wrist joints stay available to the policy only if the Phase 2 gate says fixed-wrist is not enough.
- GPU is a 24 GB card. Run the Phase 0 memory test before committing to any model.

## 2. Key risks, in order of severity

1. **The RL expert is the project.** A 24-DoF hand turning a cube face while holding the cube is a research-grade problem. If the expert fails, nothing downstream works. Phase 2 has hard fallbacks.
2. **No standard articulated Rubik's cube asset exists for MuJoCo.** We build a simplified one (section 4).
3. **Full 20-move end-to-end success will likely be near 0% for every model.** That is a valid result. The curriculum exists so the comparison still produces data at depth 1 to 5.
4. **MJX and CPU MuJoCo differ slightly in contact behaviour.** Always validate the expert in CPU MuJoCo, because rendering only works there.
5. **Library versions move fast** (LeRobot, openpi, OpenVLA-OFT, GR00T). Verify current APIs in Phase 0 instead of trusting this document.

## 3. Repo layout

```
rubik_vla/
  configs/            # yaml: env, ppo, per-model finetune, eval
  assets/             # menagerie shadow hand copy, cube xml/meshes/textures
  envs/
    cube_model.py     # builds the MJCF cube, logical cube state, move permutations
    hand_cube_env.py  # Gymnasium env (CPU) + MJX variant for training
  expert/
    train_ppo.py      # state-based goal-conditioned PPO
    eval_expert.py
  data/
    record.py         # closed-loop expert rollouts in CPU MuJoCo with rendering -> LeRobot dataset
    scramble.py       # scramble generator + kociemba solution length
  vla/
    adapters/         # one thin adapter per model (action dim, cameras, state)
    train_<model>.py
  eval/
    run_eval.py       # shared seeds across all models
    label_failures.py
    report.py         # tables and plots
  quant/              # optional phase
  PLAN.md             # this file
  RESULTS.md          # filled in as phases finish
```

Keep code minimal. No abstractions beyond what two or more models actually share.

## 4. The cube model

Physical cubies (26 bodies with contacts) are too heavy and unstable. Use a **slab model**:

- One core body (free joint, about 5.7 cm edge, light, about 90 g).
- Six face slabs, each a thin body on a 1-DoF hinge about its face normal, attached to the core. Each slab has a stiff position actuator or spring holding it at the nearest multiple of 90 degrees. Tune the holding torque and friction so a fingertip push is enough to turn it, but gravity and light contact are not.
- Only the slab currently being turned may move. Lock the other five with high gains. A real cube forbids turning two perpendicular layers at once.
- Disable collisions between slabs and the core. Keep hand-versus-slab and hand-versus-core collisions on the outer geoms only.
- **Sticker colours are a logical layer.** Keep a 54-element facelet state in Python. When a slab settles within a tolerance of a 90-degree multiple, snap it, apply the matching permutation to the facelet state, then update `model.geom_rgba` for the 54 sticker geoms. Physics never moves the colours.
- Expose: facelet state, per-slab angle, solved check, distance to solved (via `kociemba` solution length).
- Unit tests: all 18 moves (U, U', U2 and so on) applied to a solved state then inverted return to solved. Applying a random 20-move scramble then the kociemba solution returns to solved.

**Fallback if free-cube turning is too hard (see Phase 2 gate):** weld the core to a fixed stand and let the hand turn faces on a cube that does not move, then add the free core back later.

## 5. Phases

### Phase 0: Environment and feasibility (do first, report before building)

- Python env with `mujoco`, `mujoco-mjx`/`jax` (GPU), `gymnasium`, `kociemba`, `lerobot`, `bitsandbytes`, `peft`, `wandb` (optional).
- Check `MUJOCO_GL=egl` rendering works headless.
- Clone each VLA codebase. For each of OpenVLA-OFT, pi0/pi0-FAST, SmolVLA and GR00T, confirm: current install steps, how to change action dimension and add custom cameras, and whether LeRobot can train it.
- **VRAM test per model:** one LoRA/QLoRA training step at batch size 1, with gradient checkpointing, our real input shapes (2 cameras at 224x224, 24-dim state, 20-dim action, chunk 16 to 50). Record peak VRAM and step time. Also record bf16 inference VRAM and latency.
- Estimate data and training budget per model from those numbers.

**GATE 0:** table of model vs peak train VRAM vs step time vs inference latency. Say which models do not fit and propose how to handle them (smaller chunk, 4-bit, drop with a documented reason). Do not silently drop a model.

### Phase 1: Environment

1. `cube_model.py` with the tests above.
2. Hand + cube MJCF scene. Use position actuators, control at 20 Hz (physics 500 to 1000 Hz).
3. Cameras: one close top-down camera on the cube, one oblique side camera. Colours must be readable at 224x224. Look at saved frames before moving on.
4. Gymnasium CPU env plus an MJX env sharing the same model. Benchmark steps/s for both and pick the training backend. If MJX contacts are too slow or unstable, use CPU `mujoco.rollout` multi-threaded, or check whether MuJoCo Warp is mature enough.

**GATE 1:** video of a hand-scripted open-loop face turn, benchmark numbers, and a rendered frame showing readable sticker colours.

### Phase 2: RL expert (biggest risk)

Design:
- Observation (state, no images): joint pos/vel, cube pose, six slab angles, facelet state or just the target move one-hot.
- Goal: one of 12 quarter-turn face moves (6 faces x cw/ccw) plus whole-cube reorientations if needed to reach faces. Policy is goal-conditioned.
- Reward: progress of the target slab toward +/-90 degrees, snap-success bonus, penalties for cube drop, wrong-slab movement, large joint velocities, and action rate.
- PPO with domain randomisation on cube mass, friction, slab holding torque (small ranges), plus action noise.
- Curriculum inside the expert: (a) cube welded, one face, (b) cube welded, all faces, (c) cube free with soft palm support, (d) cube free.
- Termination: cube leaves the palm region, slab overshoots, or timeout.

Scoring: per-move success rate on 1000 random (state, move) pairs in CPU MuJoCo.

**GATE 2 (decision point):**
- Pass: at least 80% per-move success with the cube free. Continue.
- Partial: 80% only with the welded cube. Continue with the welded-cube task and say so in every later report. Treat the free-cube version as stretch.
- Fail: below 50% on the easiest setup after a fair budget. Stop and report. Options to offer: scripted grasp-and-twist primitives, a relaxed cube (stronger holding friction), or a simpler hand.

Do not tune the cube physics to make the policy succeed without telling the user.

### Phase 3: Dataset

- Sequence generation: random scramble of depth d, solve with `kociemba`, convert the solution to the expert's move vocabulary, run the expert closed-loop in CPU MuJoCo for each move.
- Record at 20 Hz: 2 camera images, joint state (24), action (the 20 normalised actuator targets), task string `"solve the cube"`, plus extra logged fields (facelet state, distance to solved) kept outside the training columns for evaluation.
- Add noise injection and recovery segments: perturb the action sometimes, let the expert recover, record the recovery. Without this, VLAs fail on first drift.
- Store as a LeRobot-format dataset, one dataset reused by all models. Split train/val by scramble seed.
- Sizes to start with: depth 1: about 3k episodes, depth 3: 3k, depth 5: 3k, depth 10: 2k, depth 20: 1k. Revise after Gate 0 and the first depth-1 results.
- Filter out episodes where the expert did not finish the solve.

**GATE 3:** dataset stats (episodes, frames, success of expert per depth), 3 sample videos, and a loaded batch passing through each model's dataloader.

### Phase 4: VLA fine-tuning and eval, curriculum loop

For each depth d in [1, 3, 5, 10, 20]:
1. Fine-tune each model (initialise from the previous depth's checkpoint when sensible, otherwise from the pretrained base, same rule for all models).
2. Evaluate with the shared protocol in section 6.
3. Write the results table to `RESULTS.md`.

Per-model notes (verify against current code):
- **SmolVLA:** small enough to train fully. Use as the fast baseline and first smoke test.
- **pi0 / pi0-FAST:** LoRA on the VLM, train the action expert. pi0-FAST uses discrete FAST tokens, so check the 20-dim action tokenisation length.
- **OpenVLA-OFT:** use the continuous-action L1-regression head, not the original 256-bin tokens (20 dims x chunk makes tokens too long). QLoRA if VRAM requires.
- **GR00T N1.x:** follow NVIDIA's embodiment-tag finetune recipe, define a new embodiment config for the Shadow Hand. Freeze what is needed to fit 24 GB.

Hyperparameters identical across models where the model allows it: same data, same number of gradient steps or equal wall-clock budget (state which), same chunk length, same eval seeds. Log everything (config, seed, git hash).

**GATE 4 after depth 1 and again after depth 3:** report. Do not run depths 10 and 20 for a model with 0% at depth 3 unless asked. That is a finding, not a failure to hide.

### Phase 5: Failure analysis

Automatic labelling in `label_failures.py`, using the logged facelet state and slab angles:

| Label | Rule |
|---|---|
| Wrong move | A completed turn increased distance-to-solved |
| Stall | No slab moved for more than N seconds |
| Partial turn | A slab ends in the dead zone (more than 15 degrees from a multiple of 90) at timeout |
| Undo loop | A turn followed by its inverse, repeated at least 2 times |
| Drop | Cube leaves the palm region |
| Contact fail | Fingers move to the right place but the slab does not move |
| Timeout while progressing | Distance still decreasing at timeout |

Also report, per model and depth: mean distance-to-solved reduction, fraction of moves that are correct (decrease distance by one), and the first-failure time. Save 5 failure videos per label per model, and hand-check 20 randomly chosen labelled failures to estimate labeller accuracy.

### Phase 6 (optional, only after Phase 4 results are in): Quantization

- Pick the best one or two models by success rate.
- Variants: bf16, int8, nf4 for the language/vision backbone (the action head stays higher precision unless tested). Post-training quantization first, QLoRA-aware training second if the first loses too much.
- Report success rate at the deepest depth with non-zero success, peak VRAM, inference latency, and achieved control Hz. Note whether the model can hold 20 Hz.

## 6. Evaluation protocol (shared by every model)

- Seeds: fixed list per depth, identical for all models and all quantization variants.
- Episodes: 100 per depth for depth 1 to 10, 50 for depth 20.
- Timeout: 600 control steps per scramble move.
- Success: facelet state is solved and cube is still in the hand region.
- Report: success rate with 95% Wilson interval, mean steps to solve on successes, and mean distance reduction on failures.
- Closed-loop with action chunking: state the executed chunk length (run the full chunk, or re-plan every k steps) and keep it the same for all models.
- No test-time access to the facelet state. The model gets images and joint state only.

Deliverables: `RESULTS.md` with the success-vs-depth table and plot, the failure-label breakdown per model, VRAM and latency table, and a short honest list of anything that did not work.

## 7. Working rules for Claude Code

- Follow the phase order. Never start Phase 4 before Gate 3.
- At each gate, post a short report: what ran, the numbers, what surprised you, and the proposed next step. Then wait.
- If a result forces a change to a fixed decision in section 1, ask before changing it.
- Commit small, runnable steps. Every script takes a config path and a seed.
- Cache nothing large in git. Datasets, checkpoints and videos go to `./runs/` and `./datasets/`, both in `.gitignore`.
- When something looks like it works, check it with a rendered video or a unit test, not only a metric.
- Record all library versions in `RESULTS.md` since APIs here change often.
