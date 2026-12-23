# Issues faced

Every problem met so far: what happened, what we tried, how it was solved. Newest phase last.
Status: **Solved**, **Worked around** (it works, with a cost or caveat), or **Open**.

## Summary

| # | Phase | Issue | Status |
|---|---|---|---|
| 1 | 0 | GPU has 4 GB, the plan assumed 24 GB | Open (decision) |
| 2 | 0 | Very slow package download | Solved |
| 3 | 0 | Install timed out on the NVIDIA package server | Solved |
| 4 | 0 | ROS 2 Python packages leak into the project | Worked around |
| 5 | 0 | kociemba solutions are not the shortest | Solved |
| 6 | 0 | pi0 / pi0-FAST too big for 4 GB | Worked around |
| 7 | 0 | fp16 training crashed | Solved |
| 8 | 1 | Plan's six-slab cube would block fingers | Solved (design change) |
| 9 | 1 | Cube parts collided with each other | Solved |
| 10 | 1 | A face spun far too freely | Solved |
| 11 | 1 | A face locked again one step after unlocking | Solved |
| 12 | 1 | MuJoCo ignored the moved collision box | Solved |
| 13 | 1 | Cameras showed nothing | Solved |
| 14 | 1 | A light tap unlocked a face | Solved |
| 15 | 1 | Demo motor made the face vibrate | Solved |
| 16 | 1 | Tumbling cube was thrown by the floor | Solved |
| 17 | 1 | Hand was upside down | Solved |
| 18 | 1 | Contact torque code was slow | Solved |
| 19 | 1 | Viewer crashed when closing | Worked around |
| 20 | 2 | GPU simulator rejected parts of the model | Solved |
| 21 | 2 | GPU and CPU results seemed to disagree | Solved (my test was wrong) |
| 22 | 2 | Policy learned to never touch the cube | Solved |
| 23 | 2 | Held cube: only the front face could be learned | Solved (curriculum change) |
| 24 | 2 | Free cube, all 12 turns: learning collapsed | Mostly solved: 84% overall, L and R still fail |
| 25 | 2 | Python cube rules took half of the CPU simulation time | Solved (moved to C++) |
| 26 | 2 | Training crashed: GPU out of memory | Cause found; do not run two GPU jobs at once |
| 27 | 2 | CUDA stopped working after the laptop slept | Workaround: reload the driver module |
| 28 | 2 | The hand cannot do several turns in a row | Open; worked around by placing the cube back |
| 29 | 3 | Top camera alone cannot tell D from D' | Solved: use both cameras |
| 30 | 3 | LeRobot's training log can upload itself | Solved: switched off |

---

## Phase 0: environment and feasibility

### 1. GPU has 4 GB, the plan assumed 24 GB
- **Problem:** the laptop has an RTX 3050 with 4 GB. PLAN.md assumed a 24 GB card.
- **Approach:** measured instead of guessing (`scripts/phase0/vram_test*.py`). SmolVLA fits (1.1 GB with LoRA).
  pi0 and pi0-FAST fit only with 4-bit weights (#6). OpenVLA-OFT (27 GB) and GR00T (40 GB) do not fit, by their docs.
- **Status: Open.** Which GPU to use for VLA training is still the user's decision (rented 48 GB recommended).

### 2. Very slow package download
- **Problem:** the first install wanted several GB (JAX with CUDA 12 plus a new PyTorch) at about 0.5 MB/s.
- **Approach:** found that PyTorch 2.11 for CUDA 13 and its NVIDIA libraries were already in the uv cache from an
  earlier Isaac Sim install, and resolved against those versions.
- **Solution:** `scripts/setup_env.sh` pins those versions. JAX/MJX was dropped: MuJoCo Warp does the same GPU job.

### 3. Install timed out on the NVIDIA package server
- **Problem:** `pypi.nvidia.com` timed out mid-download.
- **Approach:** the cache is keyed by package index; the cached NVIDIA wheels came from that same server.
- **Solution:** list `pypi.nvidia.com` first and set `UV_HTTP_TIMEOUT=300`. Download fell from 1.7 GB to ~0.5 GB.

### 4. ROS 2 Python packages leak into the project
- **Problem:** the shell sources ROS 2 Humble, whose Python 3.10 packages broke pytest in the Python 3.12 venv.
- **Solution:** run project commands after `unset PYTHONPATH`. ROS setup itself was not touched.

### 5. kociemba solutions are not the shortest
- **Problem:** "distance to solved" in the plan uses kociemba's solution length, but kociemba returned a solution
  longer than the scramble for 22% of depth-5 scrambles (one 3-move scramble got 11 moves).
  Demos would be longer than needed and "wrong move" failure labels would be wrong.
- **Solution:** exact shortest solution up to 6 quarter turns (meet-in-the-middle search, `envs/cube_model.py`),
  kociemba only beyond that. Tested.

### 6. pi0 / pi0-FAST too big for 4 GB
- **Problem:** 3 to 3.5 billion weights do not fit in 4 GB at normal precision.
- **Approach:** 4-bit (nf4) weights with bitsandbytes. Stock LeRobot then fails, because it reads `weight.dtype`
  to choose casts and 4-bit weights report uint8. Tried int8 (out of memory) and LoRA without gradient
  checkpointing (out of memory).
- **Solution:** `scripts/phase0/vram_test_pi0_4bit.py` patches those checks in memory. pi0 trains at 2.9 GB.
- **Caveat:** random weights, so this proves memory and speed only. Training would take ~57 h per pass at depth 1.

### 7. fp16 training crashed
- **Problem:** `GradScaler` refused gradients because LeRobot keeps some trained SmolVLA weights in bf16.
- **Solution:** cast trainable weights to fp32 in fp16 mode. Result: fp16 is no faster than bf16, so bf16 stays.

---

## Phase 1: cube and scene

### 8. Plan's six-slab cube would block fingers
- **Problem:** six overlapping face slabs, five locked: a finger pushing the top row of the front face touches the
  locked front slab there and is blocked, so the top layer could never be pushed from its side.
- **Solution:** the cube is one solid box. When contact torque on a layer stays above the breakaway limit, it splits
  into "turning layer + the other two layers", and joins again when the layer snaps. Only one layer can turn at a
  time, as on a real cube. Splitting only rewrites fields the GPU simulator can vary per world.

### 9. Cube parts collided with each other
- **Problem:** the first physics test exploded: unused collision boxes, all parked at the same point, hit each other.
- **Solution:** contact exclusions between all cube parts.

### 10. A face spun far too freely
- **Problem:** a pushed layer coasted past 180 degrees.
- **Solution:** turning damping 0.0002 → 0.001 Nm·s/rad, closer to a real cube. (An estimate, see RESULTS.md.)

### 11. A face locked again one step after unlocking
- **Problem:** the moment a layer unlocked it moved away from the finger, contact torque dropped for an instant,
  and the rule locked it again.
- **Solution:** rejoin only after 0.1 s with no push (`rejoin_s`).

### 12. MuJoCo ignored the moved collision box
- **Problem:** after splitting, the core box still behaved as a full cube.
- **Cause:** MuJoCo caches that a geom sits at its body's centre (`geom_sameframe`) and then ignores `geom_pos`.
- **Solution:** clear that flag for the boxes that move.

### 13. Cameras showed nothing
- **Problem:** rendered frames showed only the floor.
- **Cause:** boxes parked 50 m away made MuJoCo think the scene was huge, so the near clipping plane cut everything.
- **Solution:** set the scene size (`stat.extent`) by hand.

### 14. A light tap unlocked a face
- **Problem:** the first instant of a finger contact gives a force spike above the breakaway torque.
- **Solution:** the torque must stay above the limit for 10 ms (`breakaway_s`).

### 15. Demo motor made the face vibrate
- **Problem:** the viewer's test motor (velocity control) was unstable on such a light layer.
- **Solution:** constant torque plus extra damping, in the demo only.

### 16. Tumbling cube was thrown by the floor
- **Problem:** a rare numerical blow-up during turning.
- **Cause:** parked boxes are 50 m "below" the cube in its own frame. When the cube tipped, they swung through the
  infinite floor plane, which pushed back hard.
- **Solution:** parked boxes ignore the floor. Regression test added.

### 17. Hand was upside down
- **Problem:** the first scene had the cube on the **back** of the hand; fingers curled away and could not touch it.
  The first finger-turn searches found nothing because of this.
- **Solution:** use the hand orientation from MuJoCo Menagerie. Test added: flexing fingers must move the tips up.

### 18. Contact torque code was slow
- **Problem:** per-contact Python code took most of the simulation time.
- **Solution:** vectorised it; checked it gives identical torques (largest difference 7e-18).

### 19. Viewer crashed when closing
- **Problem:** MuJoCo's passive viewer dumped core at Python shutdown.
- **Solution:** exit with `os._exit(0)` after the window closes.

---

## Phase 2: RL expert

### 20. GPU simulator rejected parts of the model
- **Problems:** MuJoCo Warp does not accept the CPU flag that disables mid-phase collision; it cannot vary
  `geom_contype` per world; its data has no rotation matrices, only quaternions.
- **Solution:** clear the flag for the GPU copy; switch boxes on and off by moving them (`geom_pos`), which can vary
  per world; convert quaternions in torch. A training copy without visual-only shapes (180 stickers) runs faster.

### 21. GPU and CPU results seemed to disagree
- **Problem:** replaying the same finger motion, the cube slid ~1.5 cm on the GPU and the turn failed.
- **Approach:** compared solver settings: at rest both agree to 0.1 mm, at 10 or 100 iterations alike.
- **Cause:** my comparison was wrong: the CPU environment holds the wrist still, the GPU replay passed raw wrist values.
- **Result:** with the wrist held and small random offsets, the motion succeeds 57% on CPU and 49% on GPU (not a
  significant difference with 60 CPU trials).

### 22. Policy learned to never touch the cube
- **Problem:** first held-cube run: success went from 0.3% to 0%. The penalty for turning the wrong face (-3) and the
  joint-speed penalty outweighed the small reward for pushing.
- **Solution:** one-time credit for getting a fingertip closer and pushing harder than before in the attempt (cannot be
  farmed by holding), smaller penalties. Front face then reached 100% (1,000 of 1,000 on CPU) in 6 minutes.

### 23. Held cube: only the front face could be learned
- **Problem:** starting from the front-face policy, training all 12 turns stayed at the front face only for 9 minutes.
- **Approach:** tested whether the hand can reach each face: 2,048 worlds of random finger motion.
  Held cube: the back face never turned, top and bottom barely. Free cube: all 12 turns happened by chance, 3% drops.
- **Solution:** skip the plan's held-cube "all faces" stage and train the free cube directly.

### 24. Free cube, all 12 turns: learning collapsed (open)
- **Attempt 1:** success fell to 0% within 3 minutes; the joint-speed penalty dominated. Reduced penalties.
- **Attempt 2:** still 0%: with 12 goals, a random turn is almost always the wrong face, so the policy learned to
  turn nothing.
- **Attempt 3:** "goal adoption": in half the worlds, once a finger starts turning any face, that face
  becomes the goal, so the policy first learns to finish turns, then to start the right one. Success is counted
  only in the other half. Reached 5% at 2 minutes where earlier runs had 0%. Paused once for Isaac Sim, then
  resumed from the saved policy (`configs/ppo_d_free_all_resumed.yaml`).
  Stopped after 16 minutes at 19%: L' 81%, B 74%, R' 39%, F 22%, the other eight turns 0-3%. The adopted goals were
  always the faces the policy already liked to turn, so it never practised the others.
- **Attempt 4:** backwards curriculum. Random finger motion completes nearly every turn by chance; the
  states just before those turns are saved, and half the worlds start practice there, first 1-3 control steps before
  the end, then earlier as each turn is mastered (`Bank` in `envs/warp_env.py`, `configs/ppo_e_free_bank.yaml`).
  Success is still counted only on normal starts. First check: 76% of these starts finish with no action at all,
  against 0% of normal starts, so every goal now gives reward from the beginning. In a one-minute test U' never
  appeared and D' appeared once, so the real run collects for up to 8 minutes.
  After 18 minutes: 25% overall; D rose to 41% from 0-3%; U, U', R, F', L, B' still 0% from normal starts, though
  their practice starts moved from 3 to 13-22 steps before the end. Then the run crashed (issue 26).
  Resumed for 39 minutes: 39% overall. F', B' and U started working (56%, 61%, 21%), but L, R, U' and D' stayed at 0-3%.
- **Why those four were stuck:** replaying the saved examples works about as often for L and R as for learned turns, so
  the examples are good. But these turns are slow (27-33 steps from loose layer to finish, against 16-24 for most
  learned turns), and only 40 steps were saved: just 15-36% of their examples include the start of the motion
  (50-75% for the others). They were also rare (8-41 examples).
- **Attempt 5:** save 80 steps (a full attempt), and multiply rare examples by replaying them with small
  offsets; one 36-second pass took U' from 8 to 30 examples (`configs/ppo_f_free_bank80.yaml`).
  After 16 minutes U had doubled (21% to 41%), but practice for L, R, U' and D' had not moved earlier at all.
- **Training numbers understate the policy:** they include random exploration motion. The Gate 2 test (1000 random
  turns, CPU, no exploration) gave 64%: B, B', L' 100%, D 99%, F and R' 98%, F' 94%, U 66%, D' 19%, L, R and U' 0%.
- **Wrong guess:** that exploration noise kept those turns below the 60% needed to move practice earlier. Removing the
  noise changed almost nothing. The policy fails the harder part: 11-26% from 20-24 steps before the end, while
  replaying the recorded motions from 20 steps works 37-55% of the time.
- **Attempt 6:** use the recorded finger motions too, not only their start states: an imitation loss for
  turns that are not mastered yet (`configs/ppo_g_imitate.yaml`). The threshold is now 50%.
  After 12 minutes the Gate 2 test fell from 64% to 60%: U 66% to 45%, R' 98% to 87%, D' 19% to 7%; L and R still 0%,
  U' 2%. The imitation pulled the shared network away from turns that worked.
- **Attempt 7 (current):** back to the 64% policy with ten times weaker imitation (`configs/ppo_h_imitate_light.yaml`).
  Gate 2 test: 68% after 19 minutes, **78% after 39 minutes** (D' 96%, U 80%, U' 55%, L 29%, R 7%; B' down to 80%).
  Paused there; continue with `configs/ppo_h_imitate_light_resumed.yaml`.
- **Decision (23 December):** cubes may be solved without turns that do not work, using three opposite turns instead.
- **Result:** training on turns in a row (issue 28) also raised the Gate 2 test to **84%** (L 47%, R 6%, the rest 83 to 100%).
- **Status: mostly solved.** L and R are done as three opposite turns.

### 25. Python cube rules took half of the CPU simulation time
- **Problem:** the split/snap rules run after every physics step (25 per control step), so the Python overhead was
  about as large as the physics itself.
- **Approach:** moved the rules to `envs/cube_rules.cpp`, called through ctypes; the 25-step loop also runs in C++.
  It is compiled with g++ on first use. The facelet tables still come from Python, so they exist only once.
- **Check:** old and new rules side by side for 101,100 physics steps (random finger motion plus the recorded
  finger turn; 104 splits, 73 completed turns): identical positions, states and splits. All 50 tests pass.
- **Result:** about 2x faster (469 to 957 control steps/s with 1 process, 2,270 to 4,786 with 8). This helps
  scoring, recording and the viewer. GPU training has its own batched version of the rules and is unchanged.

### 26. Training crashed: GPU out of memory
- **Problem:** the free-cube run stopped after 18 minutes with "Failed to allocate 5242880 bytes".
- **Approach:** compared times and memory. Training had held steady near 1.5 GB of 4 GB. A separate SmolVLA training
  job started on the same GPU at 12:18:32 and our run failed at 12:18:54; a memory test then failed the same way
  while that job was starting again.
- **Cause (from the timing):** two training jobs do not fit in 4 GB.
- **Solution:** run one GPU job at a time. Checkpoints now also save the curriculum position, so a crashed run can
  continue (`configs/ppo_e_free_bank_resumed.yaml`), and the log records free GPU memory.

### 27. CUDA stopped working after the laptop slept
- **Problem:** training would not start: "CUDA unknown error" (999), although the GPU was idle and `nvidia-smi` worked.
- **Approach:** the system log showed two sleep and wake cycles and an Nvidia memory fault (Xid 31) just before.
- **Workaround:** reload the driver's CUDA module, `sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm`; a reboot
  should also clear it. Training is now started so that the laptop does not go to sleep by itself meanwhile.

### 28. The hand cannot do several turns in a row (open)
- **Problem:** the 78% policy was used to solve whole scrambles without resets (`expert/solve.py`). It solves 82 to 88%
  of 1-move scrambles, but 7 to 10% of 3-move and none of 5-move scrambles (60 each).
- **Why it was missed:** our Gate 2 test puts the cube back in the palm before every turn, so it only measures first
  turns. PLAN.md asks for random (state, move) pairs, which should include the states that turns leave behind.
- **Cause:** after one turn the cube is rotated by 54 degrees and moved by 17 mm (medians). Later turns succeed 57% of
  the time with the cube within 10 degrees of its start, 10% at 20 to 45 degrees and 5% beyond that.
- **Tried:** opening the hand between turns. No real change, because the cube stays where it is.
- **Correction:** part of the gap between training numbers and the Gate 2 test (issue 24) probably comes from this too:
  after most successes training continues from the same pose.
- **Rolled cube = fresh cube:** a cube looks the same from 24 orientations. Measured to the nearest one, the cube is off
  by only 17 degrees after a turn, not 54. Showing the policy that orientation, with the faces renamed, raised the
  second turn from 21% to 35% without training. Opening the hand between turns often dropped the cube, so it is gone.
- **Now training** (`configs/ppo_i_in_a_row.yaml`): the renamed view, 85% of successes continue from the same pose, and
  a turn that leaves the cube neat earns extra. Scoring now includes whole scrambles. Before training: 82%, 7% and 12%
  of 1-, 2- and 3-move scrambles solved (60 each).
- **Assisted alternative:** if the simulator places the cube back neatly after every turn, the 78% policy solves 100 of 100
  scrambles at every depth up to 20. This must be stated wherever such results are reported.
- **Decision (23 December):** use the assisted version for the first VLA dataset. The training above was stopped after about
  10 minutes; second turns had gone from 13% to 16%.

## Phase 3: dataset

### 29. The top camera alone cannot tell D from D'
- **Check:** before training a VLA, test whether the first picture shows which turn is needed.
- **Found:** the closest-picture test is right 90% of the time with the top camera; the errors printed (12 of 19) were all D' read as D. The bottom
  layer is hidden in the palm. With the side camera it is right 194 of 194 times.
- **Solution:** always give the models both cameras.

### 30. LeRobot's training log can upload itself
- **Found:** LeRobot 0.7.1 sends training logs to a Hugging Face Space whenever the user is logged in there. We were not
  logged in, so nothing was sent.
- **Solution:** `scripts/train_smolvla.sh` switches off both this and the model upload.
