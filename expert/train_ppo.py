"""PPO for the face-turning expert on the GPU simulator. Usage: train_ppo.py configs/ppo_x.yaml [--seed N] [--minutes M]"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import yaml

from envs.hand_cube_env import load_config
from envs.turn_task import N_ACT, N_OBS, parse_goals
from envs.warp_env import Bank, WarpCubeEnv
from expert.policy import ActorCritic

p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--minutes", type=float)
a = p.parse_args()
cfg = yaml.safe_load(open(a.config))
cfg["seed"], cfg["minutes"] = a.seed, a.minutes or cfg["minutes"]
cfg["git"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
env_cfg = load_config()
env_cfg["cube"].update(cfg["env"])
out = ROOT / "runs/phase2" / f"{cfg['name']}_s{a.seed}"
out.mkdir(parents=True, exist_ok=True)

torch.manual_seed(a.seed)
env = WarpCubeEnv(env_cfg, cfg["num_envs"], parse_goals(cfg["goals"]), seed=a.seed,
                  adopt=cfg.get("adopt", 0.0), bank=cfg.get("bank", 0.0),
                  go_on=cfg.get("go_on", 0.7), neat=cfg.get("neat", 0.0))
fair = ~env.adopts & ~env.banked  # success rates count only normal starts whose goal is never changed
resumed = torch.load(ROOT / cfg["resume"], weights_only=True) if cfg["resume"] else {}
if cfg.get("bank"):
    bank = Bank(env, parse_goals(cfg["goals"]))
    saved = ROOT / cfg["bank_file"]
    if saved.exists():
        bank.states, bank.count = (x.cuda() for x in torch.load(saved, weights_only=True))
    else:
        print("collecting random turns", flush=True)
        bank.collect(env, cfg["bank_steps"])
        print("found by random motion", bank.count.tolist(), flush=True)
        bank.amplify(env, cfg.get("bank_passes", 0))
        torch.save((bank.states, bank.count), saved)
    print("bank of random turns per goal", bank.count.tolist(), flush=True)
    if cfg.get("imitate"):
        bank.demos(env)
    if "back" in resumed:
        bank.back = resumed["back"].cuda()
    env.bank = bank
    env.reset(torch.ones(env.n, dtype=torch.bool, device="cuda"))
net = ActorCritic(cfg["hidden"], cfg["init_std"]).cuda()
if cfg["resume"]:
    net.load_state_dict(resumed["model"])
    net.log_std.data.fill_(float(torch.tensor(float(cfg["init_std"])).log()))
opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], eps=1e-5)
T, N, lr = cfg["horizon"], cfg["num_envs"], cfg["lr"]
O, A = torch.zeros(T, N, N_OBS, device="cuda"), torch.zeros(T, N, N_ACT, device="cuda")
LP, R, V, D = (torch.zeros(T, N, device="cuda") for _ in range(4))
obs, start, it, best = env.observe(), time.time(), 0, -1.0
in_a_row = torch.zeros(3, 2, device="cuda")  # [successes, attempts] of the first, second and later turns; tidiness
tidy = torch.zeros(2, device="cuda")
per_goal = torch.zeros(12, 2, device="cuda")  # decayed [successes, attempts] per quarter turn
stats = {k: 0 for k in ("success", "wrong", "dropped", "bad", "timeout")}
window, log = [], open(out / "log.jsonl", "w")


def save(name):
    extra = {"back": env.bank.back} if env.bank else {}
    torch.save({"model": net.state_dict(), "cfg": cfg, "env_cfg": env_cfg, "iteration": it, **extra}, out / "tmp.pt")
    (out / "tmp.pt").rename(out / name)  # the viewer never sees a half-written file


print(f"training {cfg['name']} for {cfg['minutes']} min, {N} worlds -> {out}", flush=True)
while time.time() - start < 60 * cfg["minutes"]:
    counts = {k: 0 for k in stats}
    with torch.no_grad():
        for t in range(T):
            net.update_stats(obs)
            dist = net.dist(obs)
            act = dist.sample()
            O[t], A[t], LP[t], V[t] = obs, act, dist.log_prob(act).sum(1), net.value(obs)
            obs, rew, terminal, timeout, info = env.step(act)
            if env.last_obs is not None:  # a time limit is not a failure: keep the value of what would follow
                rew = rew + cfg["gamma"] * net.value(env.last_obs) * timeout
            R[t], D[t] = rew, (terminal | timeout).float()
            for k in counts:
                counts[k] += (info[k] & fair).sum()
            g, ended = 2 * info["goal"][:, 0] + (info["goal"][:, 1] < 0), ((terminal | timeout) & fair).float()
            result = torch.stack([(info["success"] & fair).float(), ended], 1)
            per_goal.index_add_(0, g, result)
            in_a_row.index_add_(0, info["turns_done"].clamp(max=2), result)
            tidy += torch.stack([(info["tidy"] * info["success"] * fair).sum(), (info["success"] & fair).sum()])
        adv, last, nxt = torch.zeros_like(R), 0, net.value(obs)
        for t in reversed(range(T)):
            delta = R[t] + cfg["gamma"] * nxt * (1 - D[t]) - V[t]
            last = delta + cfg["gamma"] * cfg["lam"] * (1 - D[t]) * last
            adv[t], nxt = last, V[t]
        ret = (adv + V).flatten()
        o, ac, lp, ad, v0 = O.flatten(0, 1), A.flatten(0, 1), LP.flatten(), adv.flatten(), V.flatten()
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
    kls = []
    for _ in range(cfg["epochs"]):
        for i in torch.randperm(T * N, device="cuda").chunk(cfg["minibatches"]):
            dist = net.dist(o[i])
            new = dist.log_prob(ac[i]).sum(1)
            ratio = (new - lp[i]).exp()
            pg = -torch.min(ratio * ad[i], ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * ad[i]).mean()
            val = net.value(o[i])
            vc = v0[i] + (val - v0[i]).clamp(-cfg["clip"], cfg["clip"])
            vf = torch.max((val - ret[i]) ** 2, (vc - ret[i]) ** 2).mean()
            loss = pg + 0.5 * vf - cfg["entropy"] * dist.entropy().sum(1).mean()
            demo = env.bank.sample_demos(1024) if cfg.get("imitate") else None
            if demo:  # turns not mastered yet: also imitate the finger motions that once completed them
                loss = loss - cfg["imitate"] * net.dist(demo[0]).log_prob(demo[1]).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            kls.append(((ratio - 1) - (new - lp[i])).mean().detach())
    kl = float(torch.stack(kls).mean())
    lr = max(1e-5, lr / 1.5) if kl > 2 * cfg["target_kl"] else min(2e-3, lr * 1.5) if kl < cfg["target_kl"] / 2 else lr
    opt.param_groups[0]["lr"] = lr
    it += 1
    window = (window + [{k: int(v) for k, v in counts.items()}])[-10:]
    ends = max(1, sum(sum(w.values()) for w in window))
    rate = {k: sum(w[k] for w in window) / ends for k in stats}
    row = {"it": it, "min": round((time.time() - start) / 60, 2), "steps_M": round(it * T * N / 1e6, 2), "attempts": ends,
           **{k: round(v, 3) for k, v in rate.items()}, "reward": round(float(R.mean()), 4), "kl": round(kl, 4), "lr": lr,
           "std": round(float(net.log_std.detach().exp().mean()), 3), "sps": round(it * T * N / (time.time() - start)),
           "gpu_free_mb": torch.cuda.mem_get_info()[0] >> 20}
    log.write(json.dumps(row) + "\n")
    log.flush()
    if it % 5 == 0:
        save("latest.pt")
        if ends > 500 and rate["success"] > best:
            best = rate["success"]
            save("best.pt")
    if it % 10 == 0:
        names = [f + d for f in "URFDLB" for d in ("", "'")]
        row["per_goal"] = {n: round(float(k / c), 2) for n, (k, c) in zip(names, per_goal) if c > 0}
        row["in_a_row"] = [round(float(k / c.clamp(min=1)), 2) for k, c in in_a_row]
        row["tidy"] = round(float(tidy[0] / tidy[1].clamp(min=1)), 2)
        in_a_row.zero_(), tidy.zero_()
        if env.bank:
            row["back"] = [int(b) for b in env.bank.back]
        per_goal.zero_()
        print(json.dumps(row), flush=True)
save("latest.pt")
print("done, best training success", round(best, 3))
