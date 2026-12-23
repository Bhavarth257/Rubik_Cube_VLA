"""Many hand+cube worlds on the GPU (MuJoCo Warp), with the split/snap rules of cube_model.Cube in batched torch."""
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from envs.cube_model import FACES, NORMALS, PARKED
from envs.hand_cube_env import build_model
from envs.turn_task import ACTION_SCALE, MAX_STEPS, TIPS, nearest_symmetry, next_target, observe


def quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


class WarpCubeEnv:
    def __init__(self, cfg, n, goals, seed=0, randomize=True, adopt=0.0, bank=0.0, go_on=0.7, neat=0.0, solver_iterations=30, contacts_per_world=48):
        wp.config.quiet = True
        wp.init()
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
        self.cfg, self.c, self.n, self.goals = cfg, cfg["cube"], n, goals.cuda()
        self.rng = torch.Generator("cuda").manual_seed(seed)
        self.randomize, self.go_on, self.neat = randomize, go_on, neat
        # In this share of worlds the goal becomes whichever face a finger has started to turn (training aid only).
        self.adopts = torch.arange(n, device="cuda") < adopt * n
        # The last share of worlds starts attempts shortly before a turn that random motion once completed (see `Bank`).
        self.banked = torch.arange(n, device="cuda") >= n - bank * n
        self.bank = None
        self.allowed = torch.zeros(6, 3, dtype=torch.bool, device="cuda")
        self.allowed[self.goals[:, 0], self.goals[:, 1]] = True  # index -1 is the last column
        mjm = self.mjm = build_model(cfg, visuals=False)
        mjm.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        mjm.opt.iterations, mjm.opt.ls_iterations = solver_iterations, 20
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        self.m = mjw.put_model(mjm)
        self.m.opt.warn_overflow = 0
        self.d = mjw.put_data(mjm, mjd, nworld=n, nconmax=contacts_per_world, njmax=4 * contacts_per_world + 60)

        def per_world(name):  # give a model field one copy per world and view it from torch
            t = wp.to_torch(getattr(self.m, name))[:1].repeat(n, *[1] * (wp.to_torch(getattr(self.m, name)).ndim - 1))
            a = wp.from_torch(t.contiguous(), dtype=getattr(self.m, name).dtype)
            setattr(self.m, name, a)
            return wp.to_torch(a)

        self.geom_pos, self.geom_size = per_world("geom_pos"), per_world("geom_size")
        self.spring, self.friction = per_world("qpos_spring"), per_world("geom_friction")
        T = lambda name: wp.to_torch(getattr(self.d, name))
        self.qpos, self.qvel, self.ctrl, self.warm = T("qpos"), T("qvel"), T("ctrl"), T("qacc_warmstart")
        self.xpos, self.xquat, self.force = T("xpos"), T("xquat"), wp.to_torch(self.d.efc.force)
        self.nacon = T("nacon")
        con = self.d.contact
        self.con = {k: wp.to_torch(getattr(con, k)) for k in ("geom", "pos", "frame", "efc_address", "worldid")}

        cu = lambda x, t=torch.float32: torch.as_tensor(np.asarray(x), dtype=t, device="cuda")
        self.normals = cu(NORMALS)
        self.body, self.palm = mjm.body("cube").id, mjm.body("rh_palm").id
        self.tips = cu([mjm.body(t).id for t in TIPS], torch.long)
        self.core = mjm.geom("cube_core").id
        self.slab = cu([mjm.geom(f"slab_{f}").id for f in FACES], torch.long)
        self.sq = cu([mjm.joint(f"slab_{f}").qposadr[0] for f in FACES], torch.long)
        self.sv = cu([mjm.joint(f"slab_{f}").dofadr[0] for f in FACES], torch.long)
        hand = [j for j in range(mjm.njnt) if mjm.joint(j).name.startswith("rh_")]
        self.hq, self.hv = cu(mjm.jnt_qposadr[hand], torch.long), cu(mjm.jnt_dofadr[hand], torch.long)
        self.hand_low, self.hand_high = cu(mjm.jnt_range[hand]).T
        self.low, self.high = cu(mjm.actuator_ctrlrange).T
        self.neutral = (2 * (0 - self.low) / (self.high - self.low) - 1)[None].repeat(n, 1)
        self.q0, self.parked = cu(mjd.qpos), cu(PARKED)
        self.start_mat, self.start_pos = cu(mjd.xmat[self.body].reshape(3, 3)), cu(mjd.xpos[self.body])
        self.h, self.layer = self.c["edge"] / 2, self.c["edge"] / 6
        self.dt, self.substeps = cfg["timestep"], round(1 / cfg["control_hz"] / cfg["timestep"])

        z = lambda t: torch.zeros(n, dtype=t, device="cuda")
        self.active = z(torch.long) - 1
        self.pushed, self.quiet, self.steps = z(torch.long), z(torch.long), z(torch.long)
        self.breakaway = z(torch.float32) + self.c["breakaway"]
        self.best_push, self.best_reach = z(torch.float32), z(torch.float32) + 1
        self.goal = torch.zeros(n, 2, dtype=torch.long, device="cuda")
        self.symmetry, self.turns_done = z(torch.long), z(torch.long)  # turns_done: earlier turns without a reset
        self.target = self.neutral.clone()
        self.reset(torch.ones(n, dtype=torch.bool, device="cuda"))

    def rand(self, *shape):
        return torch.rand(*shape, device="cuda", generator=self.rng)

    # ---- resets and goals
    def new_goal(self, mask):
        k = torch.randint(len(self.goals), (self.n,), device="cuda", generator=self.rng)
        self.goal = torch.where(mask[:, None], self.goals[k], self.goal)
        self.steps[mask] = 0
        self.best_push[mask], self.best_reach[mask] = 0, 1.0

    def reset(self, mask):
        self.new_goal(mask)
        self.symmetry[mask], self.turns_done[mask] = 0, 0
        w = mask.nonzero()[:, 0]
        if not len(w):
            return
        q = self.q0.repeat(len(w), 1)
        target = self.neutral[w].clone()
        if self.randomize:  # start with the fingers partly moved, so that the policy also works mid-solve
            amount = 0.35 * self.rand(len(w), 1)
            target[:, 2:] = (target[:, 2:] + amount * (2 * self.rand(len(w), 18) - 1)).clamp(-1, 1)
            self.breakaway[w] = self.c["breakaway"] * (0.8 + 0.4 * self.rand(len(w)))
            cube_geoms = torch.cat([self.slab, self.slab.new_tensor([self.core])])
            self.friction[w[:, None], cube_geoms, 0] = self.c["pad_friction"] * (0.8 + 0.4 * self.rand(len(w), 1))
        self.qpos[w], self.qvel[w], self.warm[w] = q, 0, 0
        self.target[w] = target
        self.ctrl[w] = self.low + (target + 1) / 2 * (self.high - self.low)
        self._join(mask)
        if self.bank is not None:
            self.bank.start(self, mask & self.banked)

    def snapshot(self):
        """Everything needed to continue from here: [world, state]."""
        return torch.cat([self.qpos, self.qvel, self.target, self.active[:, None].float()], 1)

    def restore(self, w, snap):
        q, v, target, active = snap.split([self.qpos.shape[1], self.qvel.shape[1], self.target.shape[1], 1], 1)
        mask, face = torch.zeros(self.n, dtype=torch.bool, device="cuda"), torch.zeros(self.n, dtype=torch.long, device="cuda")
        turning = active[:, 0] >= 0
        mask[w[turning]], face[w[turning]] = True, active[turning, 0].long()
        self._split(mask, face)
        self.qpos[w], self.qvel[w], self.warm[w], self.target[w] = q, v, 0, target
        self.ctrl[w] = self.low + (target + 1) / 2 * (self.high - self.low)

    # ---- the split/snap rules, same as cube_model.Cube
    def _join(self, mask):
        w = mask.nonzero()[:, 0]
        self.geom_pos[w, self.core], self.geom_size[w, self.core] = 0, self.h
        self.geom_pos[w[:, None], self.slab] = self.parked
        self.spring[w[:, None], self.sq] = 0
        self.qpos[w[:, None], self.sq] = 0
        self.qvel[w[:, None], self.sv] = 0
        self.active[w], self.pushed[w] = -1, 0

    def _split(self, mask, face):
        w = mask.nonzero()[:, 0]
        if not len(w):
            return
        self._join(mask)
        k = face[w]
        nrm = self.normals[k]
        self.active[w], self.quiet[w] = k, 0
        self.geom_pos[w, self.core] = -self.layer * nrm
        self.geom_size[w, self.core] = torch.where(nrm != 0, 2 * self.layer, self.h)
        self.geom_pos[w, self.slab[k]] = 2 * self.layer * nrm

    def layer_torque(self):
        """[world, 6] contact torque of each layer about its face axis."""
        out = torch.zeros(self.n, 6, device="cuda")
        nc = min(int(self.nacon[0]), len(self.con["worldid"]))
        geom, w, adr = self.con["geom"][:nc], self.con["worldid"][:nc].long(), self.con["efc_address"][:nc, 0].long()
        moving = torch.where(self.active >= 0, self.slab[self.active.clamp(min=0)], -2)[w]
        on1 = (geom[:, 0] == self.core) | (geom[:, 0] == moving)
        on2 = (geom[:, 1] == self.core) | (geom[:, 1] == moving)
        idx = ((on1 | on2) & (adr >= 0)).nonzero()[:, 0]
        if not len(idx):
            return out
        w, adr, moving, on2 = w[idx], adr[idx], moving[idx], on2[idx]
        f = self.force[w[:, None], adr[:, None] + torch.arange(3, device="cuda")]
        rot = quat_to_mat(self.xquat[:, self.body])[w]
        f = torch.einsum("cij,ci->cj", self.con["frame"][idx].reshape(-1, 3, 3), f)
        f = torch.einsum("ci,cij->cj", f, rot) * torch.where(on2, 1.0, -1.0)[:, None]
        arm = torch.einsum("ci,cij->cj", self.con["pos"][idx] - self.xpos[w, self.body], rot)
        about = torch.linalg.cross(arm, f) @ self.normals.T
        side = torch.where(on2, geom[idx, 1], geom[idx, 0])
        aligned = self.active[w] < 0
        on_moving = (side == moving)[:, None] & (torch.arange(6, device="cuda") == self.active[w][:, None])
        out.index_add_(0, w, about * torch.where(aligned[:, None], arm @ self.normals.T > self.layer, on_moving))
        return out

    def _rules(self):
        """One rule update after a physics step. Returns (clockwise quarters, face) of turns completed now."""
        torque = self.layer_torque()
        self.torque = torque
        idle = self.active < 0
        top, face = torque.abs().max(1)
        self.pushed = torch.where(idle & (top > self.breakaway), self.pushed + 1, 0)
        k = self.active.clamp(min=0)
        row = torch.arange(self.n, device="cuda")
        q, v = self.qpos[row, self.sq[k]], self.qvel[row, self.sv[k]]
        quarters = torch.round(q / (torch.pi / 2))
        self.spring[row[~idle], self.sq[k[~idle]]] = quarters[~idle] * torch.pi / 2
        near = ((q - quarters * torch.pi / 2).abs() <= np.radians(self.c["snap_deg"])) & (v.abs() <= self.c["snap_speed"])
        rest = ~idle & near & (quarters == 0)
        own = torque[row, k].abs()
        self.quiet = torch.where(rest & (own <= 0.1 * self.breakaway), self.quiet + 1, 0)
        done = ~idle & near & (quarters != 0)
        result = torch.where(done, -quarters, 0).long(), torch.where(done, k, -1)
        self._join(done | (rest & (self.quiet * self.dt > self.c["rejoin_s"])))
        self._split(idle & (self.pushed * self.dt >= self.c["breakaway_s"] - 1e-9), face)
        return result

    # ---- environment
    def angle(self):
        """Clockwise angle (rad) and speed of the turning layer, 0 if aligned."""
        row, k = torch.arange(self.n, device="cuda"), self.active.clamp(min=0)
        on = (self.active >= 0).float()
        return -self.qpos[row, self.sq[k]] * on, -self.qvel[row, self.sv[k]] * on

    def reach(self):
        """Distance (m) from the nearest fingertip to the surface of the goal layer."""
        local = torch.einsum("bti,bij->btj", self.xpos[:, self.tips] - self.xpos[:, self.body][:, None],
                             quat_to_mat(self.xquat[:, self.body]))
        n = self.normals[self.goal[:, 0]][:, None]
        half = torch.where(n != 0, self.layer, self.h)
        return ((local - 2 * self.layer * n).abs() - half).clamp(min=0).norm(dim=2).min(1)[0]

    def observe(self):
        mjw.kinematics(self.m, self.d)
        angle, speed = self.angle()
        return observe(self.qpos[:, self.hq], self.qvel[:, self.hv], self.xpos[:, self.body],
                       quat_to_mat(self.xquat[:, self.body]), self.xpos[:, self.palm], self.xpos[:, self.tips],
                       self.active, angle, speed, self.goal, self.target, self.symmetry)

    def simulate(self, target):
        """One control step with absolute normalised targets. Returns turned quarters per face [world, 6]."""
        self.target = target
        self.ctrl[:] = self.low + (target + 1) / 2 * (self.high - self.low)
        turned = torch.zeros(self.n, 7, dtype=torch.long, device="cuda")
        self.push = torch.zeros(self.n, 6, device="cuda")
        for _ in range(self.substeps):
            mjw.step(self.m, self.d)
            quarters, face = self._rules()
            turned.scatter_add_(1, face[:, None] % 7, quarters[:, None])
            self.push += self.torque / self.substeps
        return turned[:, :6]

    def step(self, action):
        row = torch.arange(self.n, device="cuda")
        face, sign = self.goal[:, 0], self.goal[:, 1]
        before = torch.where(self.active == face, sign * self.angle()[0], 0.0)
        turned = self.simulate(next_target(self.target, action))
        self.steps += 1
        self.solved = turned[row, face] == sign
        others = turned.abs().sum(1) - turned[row, face].abs()
        wrong = ((turned[row, face] != 0) & ~self.solved) | (others > 0)
        success = self.solved & ~wrong
        after = torch.where(self.active == face, sign * self.angle()[0], 0.0)
        after = torch.where(success, torch.pi / 2, after)
        off_angle = torch.where((self.active >= 0) & (self.active != face), self.angle()[0].abs(), 0.0)
        dropped = torch.zeros_like(success) if self.c["weld"] else (
            self.xpos[:, self.body, 2] < self.xpos[:, self.palm, 2] - 0.01)
        bad = ~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1)
        push = (-sign * self.push[row, face] / self.c["breakaway"]).clamp(-1, 1)  # clockwise = negative torque
        # One-time credit for getting closer and pushing harder than before in this attempt: cannot be farmed.
        new_push, dist = torch.maximum(self.best_push, push), self.reach()
        first = self.steps == 1
        reached = torch.where(first, 0.0, (self.best_reach - dist).clamp(min=0) / 0.05)
        hint = (new_push - self.best_push) + reached
        self.best_push, self.best_reach = new_push, torch.where(first, dist, torch.minimum(self.best_reach, dist))
        v = self.qvel[:, self.hv].clamp(-20, 20)
        reward = (6 * (after - before) / (torch.pi / 2) + 8 * success - 0.1 * wrong - 3 * dropped + hint
                  - 0.1 * off_angle - 0.0002 * action.clamp(-1, 1).square().sum(1) - 0.00001 * v.square().sum(1) - 0.005)
        symmetry, tilt = nearest_symmetry(quat_to_mat(self.xquat[:, self.body]), self.start_mat)
        shift = (self.xpos[:, self.body] - self.start_pos).norm(dim=1)
        tidy = torch.exp(-(tilt / 0.35).square() - (shift / 0.015).square())  # 1: the cube lies as at the start
        reward = torch.where(bad, -3.0, reward + self.neat * tidy * success)
        terminal = success | wrong | dropped | bad
        timeout = ~terminal & (self.steps >= MAX_STEPS)
        info = {"success": success, "wrong": wrong, "dropped": dropped, "bad": bad, "timeout": timeout,
                "goal": self.goal.clone(), "steps": self.steps.clone(), "turns_done": self.turns_done.clone(),
                "tidy": tidy}
        # After a success usually keep going from this hand pose with a new goal, as in a real solve.
        angle, way = self.angle()[0], torch.sign(self.angle()[0]).long()
        k = self.active.clamp(min=0)
        switch = (self.adopts & ~terminal & ~timeout & (self.active >= 0) & (angle.abs() > 0.1)
                  & ((k != face) | (way != sign)) & self.allowed[k, way])
        self.goal = torch.where(switch[:, None], torch.stack([k, way], 1), self.goal)
        self.best_push[switch], self.best_reach[switch] = 1, 0
        full = (terminal & ~success) | timeout | (success & (self.banked | (self.rand(self.n) > self.go_on)))
        if self.bank is not None:
            self.bank.score(self, terminal | timeout, success)
        self.last_obs = self.observe() if timeout.any() else None
        self.new_goal(success & ~full)
        self.symmetry = torch.where(success & ~full, symmetry, self.symmetry)
        self.turns_done += success & ~full
        self.reset(full)
        return self.observe(), reward, terminal, timeout, info


class Bank:
    """Start states for a backwards curriculum: turns that random finger motion completed, up to LENGTH steps earlier.

    Practice on a goal starts at most `back[goal]` steps before the turn completed. The start moves earlier each time
    the policy masters the current one, until it is the normal start of an attempt. Training aid only.
    """
    LENGTH, PER_GOAL = MAX_STEPS, 128  # a full attempt: slow turns need the whole run-up

    def __init__(self, env, goals, back=3):
        self.goals = goals.cuda()
        self.index = torch.full((6, 3), -1, device="cuda")
        self.index[self.goals[:, 0], self.goals[:, 1]] = torch.arange(len(goals), device="cuda")
        self.states = torch.zeros(len(goals), self.PER_GOAL, self.LENGTH, env.snapshot().shape[1], device="cuda")
        self.count = torch.zeros(len(goals), dtype=torch.long, device="cuda")
        self.back = torch.full((len(goals),), float(back), device="cuda")
        self.tally = torch.zeros(len(goals), 2, device="cuda")

    def collect(self, env, steps, enough=20):
        """Random motion that respects the policy's speed limit; keeps the run-up to every clean single turn.
        Stops after `steps` control steps, or once every goal has `enough` turns."""
        everyone = torch.ones(env.n, dtype=torch.bool, device="cuda")
        env.reset(everyone)
        env.observe()
        age, past = torch.zeros(env.n, dtype=torch.long, device="cuda"), env.snapshot()[:, None].repeat(1, self.LENGTH, 1)
        aim = 2 * env.rand(env.n, 18) - 1
        for _ in range(steps):
            if self.count.min() >= enough:
                break
            past = torch.cat([past[:, 1:], env.snapshot()[:, None]], 1)
            aim = torch.where(env.rand(env.n, 1) < 0.12, 2 * env.rand(env.n, 18) - 1, aim)
            turned = env.simulate(next_target(env.target, (aim - env.target[:, 2:]) / ACTION_SCALE))
            age += 1
            finite = torch.isfinite(env.qpos).all(1) & torch.isfinite(env.qvel).all(1)
            held = env.xpos[:, env.body, 2] >= env.xpos[:, env.palm, 2] - 0.01
            clean = (turned.abs().sum(1) == 1) & finite & held
            self._keep(turned, clean, past)
            over = (turned != 0).any(1) | ~finite | ~held | (age >= MAX_STEPS)
            if over.any():
                env.reset(over)
                env.observe()
                aim[over], age[over] = 2 * env.rand(int(over.sum()), 18) - 1, 0
                past[over] = env.snapshot()[over][:, None]

    def _keep(self, turned, clean, past):
        for w in clean.nonzero()[:, 0].tolist():
            face = int(turned[w].abs().argmax())
            g = int(self.index[face, turned[w, face]])
            if g >= 0:
                self.states[g, self.count[g] % self.PER_GOAL] = past[w]  # newest last
                self.count[g] += 1

    def amplify(self, env, passes, noise=0.1):
        """More examples of rare turns: replay their finger motions with small offsets, keep what still turns the face."""
        first, row = env.qpos.shape[1] + env.qvel.shape[1], torch.arange(env.n, device="cuda")
        for _ in range(passes):
            rare = (self.count > 0) & (self.count < self.PER_GOAL)
            if not rare.any():
                return
            g = torch.multinomial(rare.float(), env.n, replacement=True, generator=env.rng)
            source = self.states[g, (env.rand(env.n) * self.count[g]).long()]
            motion = source[..., first:first + env.target.shape[1]]
            motion = torch.cat([motion, 2 * motion[:, -1:] - motion[:, -2:-1]], 1)  # the last action was not stored
            env.reset(torch.ones(env.n, dtype=torch.bool, device="cuda"))
            env.restore(row, source[:, 0])
            env.observe()
            past, live = env.snapshot()[:, None].repeat(1, self.LENGTH, 1), torch.ones_like(row, dtype=torch.bool)
            offset = noise * (2 * env.rand(env.n, 18) - 1)
            for t in range(self.LENGTH + 5):
                past = torch.cat([past[:, 1:], env.snapshot()[:, None]], 1)
                aim = (motion[:, min(t + 1, self.LENGTH), 2:] + offset).clamp(-1, 1)
                turned = env.simulate(next_target(env.target, (aim - env.target[:, 2:]) / ACTION_SCALE))
                live &= torch.isfinite(env.qpos).all(1) & torch.isfinite(env.qvel).all(1)
                live &= env.xpos[:, env.body, 2] >= env.xpos[:, env.palm, 2] - 0.01
                wanted = turned[row, self.goals[g, 0]] == self.goals[g, 1]
                self._keep(turned, live & wanted & (turned.abs().sum(1) == 1), past)
                live &= ~(turned != 0).any(1)

    def demos(self, env, steps=45):
        """Observations and actions of the last `steps` control steps of every example: [goal, example * step, ...]."""
        first, everyone = env.qpos.shape[1] + env.qvel.shape[1], torch.ones(env.n, dtype=torch.bool, device="cuda")
        target = self.states[:, :, -steps - 1:, first:first + env.target.shape[1]]
        self.actions = ((target[:, :, 1:, 2:] - target[:, :, :-1, 2:]) / ACTION_SCALE).clamp(-1, 1).flatten(1, 2)
        snaps, obs = self.states[:, :, -steps - 1:-1].flatten(1, 2), []
        flat, goal = snaps.flatten(0, 1), self.goals.repeat_interleave(snaps.shape[1], 0)
        for i in range(0, len(flat), env.n):
            part = flat[i:i + env.n]
            w = torch.arange(len(part), device="cuda")
            env.reset(everyone)
            env.restore(w, part)
            env.goal[w] = goal[i:i + env.n]
            obs.append(env.observe()[w].clone())
        self.obs = torch.cat(obs).reshape(*snaps.shape[:2], -1)

    def sample_demos(self, n):
        """Random demonstration steps of the goals that are not mastered yet, or None."""
        todo = (self.back < self.LENGTH).nonzero()[:, 0]
        if not len(todo):
            return None
        g = todo[torch.randint(len(todo), (n,), device="cuda")]
        per_example = self.obs.shape[1] // self.PER_GOAL
        i = (torch.rand(n, device="cuda") * self.count[g].clamp(max=self.PER_GOAL) * per_example).long()
        return self.obs[g, i], self.actions[g, i]

    def start(self, env, mask):
        w = mask.nonzero()[:, 0]
        have = self.count > 0
        if not len(w) or not have.any():
            return
        # more practice for the goals whose start is still close to the end
        g = torch.multinomial(have * (1.2 - self.back / self.LENGTH), len(w), replacement=True, generator=env.rng)
        which = (env.rand(len(w)) * self.count[g].clamp(max=self.PER_GOAL)).long()
        back = 1 + (env.rand(len(w)) * self.back[g].floor()).long()
        env.restore(w, self.states[g, which, self.LENGTH - back])
        env.goal[w] = self.goals[g]

    def score(self, env, ended, success):
        g = self.index[env.goal[:, 0], env.goal[:, 1]]
        w = env.banked & ended & (g >= 0)
        self.tally.index_add_(0, g[w], torch.stack([success[w].float(), torch.ones_like(success[w]).float()], 1))
        full = self.tally[:, 1] >= 100
        good = full & (self.tally[:, 0] > 0.5 * self.tally[:, 1])
        self.back = torch.where(good, self.back + 1, self.back).clamp(max=self.LENGTH)
        self.tally[full] = 0
