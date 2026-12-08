"""Actor-critic for the Aegis env (our own code). Factorised categorical actor (4 channels x 7 bins), separate critic,
running observation normalisation. A numpy forward pass is provided for rollout workers and match-time inference."""
import numpy as np
import torch
import torch.nn as nn

from .env import BINS
from .obs import OBS_SIZE, layout_array, layout_of

N_CH = 4


def mlp(sizes, act=nn.Tanh):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), act()]
    return nn.Sequential(*layers[:-1])


class ActorCritic(nn.Module):
    def __init__(self, hidden=(512, 512, 512), obs_size=OBS_SIZE):
        super().__init__()
        self.actor = mlp([obs_size, *hidden, N_CH * BINS])
        self.critic = mlp([obs_size, *hidden, 1])
        self.register_buffer("mu", torch.zeros(obs_size))
        self.register_buffer("var", torch.ones(obs_size))
        self.register_buffer("count", torch.tensor(1e-4))

    def norm(self, x):
        return torch.clamp((x - self.mu) / torch.sqrt(self.var + 1e-8), -10.0, 10.0)

    def update_norm(self, x):
        b_mu, b_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = b_mu - self.mu
        tot = self.count + n
        self.mu += d * n / tot
        self.var = (self.var * self.count + b_var * n + d * d * self.count * n / tot) / tot
        self.count = tot

    def dist(self, x, temp=1.0):
        logits = self.actor(self.norm(x)).view(-1, N_CH, BINS)
        return torch.distributions.Categorical(logits=logits / temp)

    def value(self, x):
        return self.critic(self.norm(x)).squeeze(-1)


class NumpyPolicy:
    """CPU inference without torch overhead: weights exported from ActorCritic."""

    def __init__(self, state):
        self.W = [(state[f"actor.{i}.weight"], state[f"actor.{i}.bias"]) for i in range(0, 100, 2)
                  if f"actor.{i}.weight" in state]
        self.mu, self.sd = state["mu"], np.sqrt(state["var"] + 1e-8)
        self.n_hist, self.ground, self.extra = layout_of(state)

    def logits(self, obs):
        x = np.clip((obs - self.mu) / self.sd, -10.0, 10.0)
        for k, (w, b) in enumerate(self.W):
            x = x @ w.T + b
            if k < len(self.W) - 1:
                x = np.tanh(x)
        return x.reshape(N_CH, BINS)

    def act(self, obs, rng=None, temp=1.0):
        lg = self.logits(obs)
        if rng is None:
            return lg.argmax(axis=1), None
        lg = lg / temp
        p = np.exp(lg - lg.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        a = np.array([rng.choice(BINS, p=p[c]) for c in range(N_CH)])
        logp = float(np.sum(np.log(p[np.arange(N_CH), a] + 1e-12)))
        return a, logp


def export(model: ActorCritic, layout=None):
    """layout = (n_hist, ground, extra): written as obs_layout so every loader can check it (rl/obs.layout_of)."""
    st = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in model.state_dict().items()}
    if layout is not None:
        st["obs_layout"] = layout_array(*layout)
    return st
