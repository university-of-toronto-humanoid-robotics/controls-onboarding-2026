"""
Shared building blocks: networks, replay buffer, evaluation. You do not need to
edit this file, but you will use everything in it.
"""

import random

import numpy as np
import torch
import torch.nn as nn

from env import PushEnv

DEVICE = torch.device("cpu")   # the networks are tiny; the CPU is fast enough


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEVICE)


def load_demos(path="data/demos.npz"):
    """Returns a dict of numpy arrays: obs, action, reward, next_obs, terminated, episode, episode_success."""
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

def mlp(in_dim, out_dim, hidden=(256, 256), layer_norm=False):
    layers, d = [], in_dim
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(nn.ReLU())
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class DeterministicPolicy(nn.Module):
    """obs -> action in [-1, 1]. Used by BC and DAgger."""

    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(obs_dim, act_dim, hidden)

    def forward(self, obs):
        return torch.tanh(self.net(obs))

    @torch.no_grad()
    def act(self, obs):
        """numpy obs (obs_dim,) -> numpy action (act_dim,)."""
        return self(to_tensor(obs)[None])[0].cpu().numpy()


class TanhGaussianActor(nn.Module):
    """Stochastic policy for SAC / RLPD: a Gaussian squashed through tanh."""

    LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0

    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden)

    def forward(self, obs):
        """Returns (action, log_prob) for a reparameterised sample, so gradients flow through it.

        action:   (B, act_dim) in [-1, 1]
        log_prob: (B,) log-density of that action under the current policy
        """
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        dist = torch.distributions.Normal(mean, log_std.exp())
        pre_tanh = dist.rsample()
        action = torch.tanh(pre_tanh)
        # Change of variables for the tanh squashing.
        log_prob = dist.log_prob(pre_tanh) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        obs = to_tensor(obs)[None]
        if deterministic:
            mean, _ = self.net(obs).chunk(2, dim=-1)
            return torch.tanh(mean)[0].cpu().numpy()
        return self(obs)[0][0].cpu().numpy()


class EnsembleLinear(nn.Module):
    """N independent linear layers evaluated in one batched matmul."""

    def __init__(self, n, in_dim, out_dim):
        super().__init__()
        bound = 1 / np.sqrt(in_dim)
        self.weight = nn.Parameter(torch.empty(n, in_dim, out_dim).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n, 1, out_dim).uniform_(-bound, bound))

    def forward(self, x):            # x: (n, B, in_dim)
        return torch.baddbmm(self.bias, x, self.weight)


class EnsembleCritic(nn.Module):
    """An ensemble of N Q-networks with LayerNorm (as in RLPD).

    critic(obs, action) -> (N, B) tensor: one Q-value estimate per ensemble member.
    """

    def __init__(self, obs_dim, act_dim, n_critics=10, hidden=256):
        super().__init__()
        self.n = n_critics
        self.layers = nn.ModuleList([
            EnsembleLinear(n_critics, obs_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            EnsembleLinear(n_critics, hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            EnsembleLinear(n_critics, hidden, 1),
        ])

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1).unsqueeze(0).expand(self.n, -1, -1)
        for layer in self.layers:
            x = layer(x)
        return x.squeeze(-1)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Fixed-size buffer of transitions. sample() returns a dict of torch tensors."""

    KEYS = ("obs", "action", "reward", "next_obs", "terminated")

    def __init__(self, obs_dim, act_dim, capacity=1_000_000):
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.data = {
            "obs": np.zeros((capacity, obs_dim), np.float32),
            "action": np.zeros((capacity, act_dim), np.float32),
            "reward": np.zeros(capacity, np.float32),
            "next_obs": np.zeros((capacity, obs_dim), np.float32),
            "terminated": np.zeros(capacity, np.float32),
        }

    @classmethod
    def from_demos(cls, demos):
        buf = cls(demos["obs"].shape[1], demos["action"].shape[1], capacity=len(demos["obs"]))
        for i in range(len(demos["obs"])):
            buf.add(*(demos[k][i] for k in cls.KEYS))
        return buf

    def add(self, obs, action, reward, next_obs, terminated):
        for k, v in zip(self.KEYS, (obs, action, reward, next_obs, terminated)):
            self.data[k][self.ptr] = v
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return {k: to_tensor(v[idx]) for k, v in self.data.items()}

    def __len__(self):
        return self.size


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

EVAL_SEED = 10_000   # evaluation episodes never overlap the demo episodes


def run_episode(env, act_fn, seed=None):
    """Roll out act_fn(obs) -> action for one episode. Returns (return, success)."""
    obs, total = env.reset(seed=seed), 0.0
    while True:
        obs, reward, terminated, truncated, info = env.step(act_fn(obs))
        total += reward
        if terminated or truncated:
            return total, info["success"]


def evaluate(act_fn, episodes=50):
    """Success rate and mean return of act_fn on a fixed set of evaluation episodes."""
    env = PushEnv()
    results = [run_episode(env, act_fn, seed=EVAL_SEED + i) for i in range(episodes)]
    returns, successes = zip(*results)
    return {"success_rate": float(np.mean(successes)), "mean_return": float(np.mean(returns))}


# ---------------------------------------------------------------------------
# Saving / loading trained policies
# ---------------------------------------------------------------------------

POLICY_CLASSES = {"bc": DeterministicPolicy, "dagger": DeterministicPolicy, "rlpd": TanhGaussianActor}


def save_policy(policy, algo, path):
    torch.save({"algo": algo, "state_dict": policy.state_dict()}, path)


def load_policy(path):
    from env import ACT_DIM, OBS_DIM
    ckpt = torch.load(path, map_location=DEVICE)
    policy = POLICY_CLASSES[ckpt["algo"]](OBS_DIM, ACT_DIM)
    policy.load_state_dict(ckpt["state_dict"])
    return policy


def act_fn(policy):
    """numpy obs -> numpy action, deterministic (for evaluation and watching)."""
    if isinstance(policy, TanhGaussianActor):
        return lambda obs: policy.act(obs, deterministic=True)
    return policy.act
