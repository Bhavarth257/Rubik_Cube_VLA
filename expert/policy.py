"""Actor-critic with observation normalisation."""
import torch
from torch import nn

from envs.turn_task import N_ACT, N_OBS


def mlp(sizes, out, gain):
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.ELU()]
    last = nn.Linear(sizes[-1], out)
    nn.init.orthogonal_(last.weight, gain)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class ActorCritic(nn.Module):
    def __init__(self, hidden=(512, 256, 128), init_std=0.6):
        super().__init__()
        self.actor = mlp([N_OBS, *hidden], N_ACT, 0.01)
        self.critic = mlp([N_OBS, *hidden], 1, 1.0)
        self.log_std = nn.Parameter(torch.full((N_ACT,), float(init_std)).log())
        self.register_buffer("mean", torch.zeros(N_OBS))
        self.register_buffer("var", torch.ones(N_OBS))
        self.register_buffer("count", torch.tensor(1e-4))

    def update_stats(self, x):
        n, m, v = x.shape[0], x.mean(0), x.var(0)
        total, delta = self.count + n, m - self.mean
        self.var.copy_((self.var * self.count + v * n + delta**2 * self.count * n / total) / total)
        self.mean.add_(delta * n / total)
        self.count.copy_(total)

    def norm(self, x):
        return ((x - self.mean) / (self.var + 1e-4).sqrt()).clamp(-5, 5)

    def dist(self, x):
        return torch.distributions.Normal(self.actor(self.norm(x)), self.log_std.clamp(-3, 0.3).exp())

    def value(self, x):
        return self.critic(self.norm(x))[:, 0]

    def act(self, x):
        """Deterministic action."""
        return self.actor(self.norm(x)).clamp(-1, 1)


def load_policy(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    net = ActorCritic(ck["cfg"]["hidden"]).to(device)
    net.load_state_dict(ck["model"])
    return net.eval(), ck
