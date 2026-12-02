"""
Task 3: RLPD (Reinforcement Learning with Prior Data). THIS IS YOUR FILE.

Paper: Ball, Smith, Kostrikov, Levine. "Efficient Online Reinforcement Learning
with Offline Data", ICML 2023. https://arxiv.org/abs/2302.02948
Reading: https://rlinf.readthedocs.io/en/latest/rst_source/reference/algorithms/rlpd.html

BC and DAgger can at best copy their teacher. RLPD uses the reward instead, so
it can become better than the (noisy) demos. It is ordinary online off-policy
RL (Soft Actor-Critic) with a few small changes that make prior data useful:

  * Symmetric sampling: every minibatch is half demo data, half online data.
  * LayerNorm in the critic: stops Q-values from exploding on actions the
    data never covers (already in EnsembleCritic in common.py).
  * A large critic ensemble, and the target uses the min over a small random
    subset of it: reduces over-estimation without being overly pessimistic.
  * High update-to-data (UTD) ratio: several critic updates per env step.

Fill in the methods marked TODO:
    3a  sample_batch()       symmetric sampling
    3b  critic_loss()        soft Bellman target with a random ensemble subset
    3c  actor_loss()         maximise Q and entropy
    3d  temperature_loss()   tune the entropy weight automatically
    3e  soft_update()        slowly track the critic with the target critic
    3f  update()             one env step's worth of learning (UTD loop)

Run it with  `python train.py rlpd`.

Shapes to remember:
    batch[k]                      (B, ...) tensors: obs, action, reward, next_obs, terminated
    self.critic(obs, action)      (N, B)   one Q-value per ensemble member
    self.actor(obs)               (action (B, act_dim), log_prob (B,)), differentiable sample
    self.alpha                    the current entropy temperature (a positive scalar tensor)
"""

import copy

import numpy as np
import torch

from common import EnsembleCritic, ReplayBuffer, TanhGaussianActor, evaluate
from env import ACT_DIM, OBS_DIM, PushEnv

CONFIG = dict(
    total_steps=15_000,     # environment steps of online interaction
    batch_size=256,         # half demos, half online
    utd_ratio=4,            # critic updates per env step (the paper uses 20, slower on a laptop)
    gamma=0.99,             # discount
    tau=0.005,              # target network update rate
    lr=3e-4,
    n_critics=10,           # ensemble size
    n_subset=2,             # ensemble members used in the target
    init_temperature=0.1,
    entropy_backup=True,    # include the entropy bonus in the critic target
    eval_every=5_000,
    eval_episodes=20,
)


class RLPD:
    def __init__(self, cfg=CONFIG):
        self.cfg = cfg
        self.actor = TanhGaussianActor(OBS_DIM, ACT_DIM)
        self.critic = EnsembleCritic(OBS_DIM, ACT_DIM, cfg["n_critics"])
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(np.log(cfg["init_temperature"]), requires_grad=True)
        self.target_entropy = -float(ACT_DIM)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg["lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["lr"])
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg["lr"])

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def sample_batch(self, offline, online):
        """A minibatch of cfg["batch_size"] transitions: half from the demos, half online.

        offline, online: ReplayBuffer. buffer.sample(n) returns a dict of tensors.
        returns: one dict with the same keys, the two halves joined together.
        """
        # TODO (Task 3a): symmetric sampling.
        raise NotImplementedError("Task 3a: sample_batch()")

    def critic_loss(self, batch):
        """Soft Q-learning loss for every ensemble member. Returns a scalar tensor."""
        # TODO (Task 3b): critic loss.
        #   Target (no gradients flow through it):
        #     - sample the next action and its log-prob from the CURRENT actor at next_obs
        #     - evaluate it with the TARGET critic, pick cfg["n_subset"] random ensemble
        #       members and take the most pessimistic of their estimates
        #     - if cfg["entropy_backup"], add the entropy bonus (weighted by alpha)
        #     - bootstrap: reward now + discounted value later, with no future
        #       value after a terminal transition
        #   Loss: every ensemble member regresses its Q(obs, action) onto that same target.
        raise NotImplementedError("Task 3b: critic_loss()")

    def actor_loss(self, batch):
        """Returns (loss, log_prob). log_prob is detached, for the temperature update."""
        # TODO (Task 3c): actor loss.
        #   Sample fresh actions from the actor at batch["obs"]. The actor wants
        #   actions the critic ensemble values highly (use the ensemble mean), while
        #   staying random, which the entropy bonus rewards (weighted by alpha,
        #   which is treated as a constant here).
        raise NotImplementedError("Task 3c: actor_loss()")

    def temperature_loss(self, log_prob):
        """Loss for log_alpha. Returns a scalar tensor."""
        # TODO (Task 3d): automatic temperature tuning.
        #   If the policy's entropy is below self.target_entropy, alpha should grow
        #   (more reward for randomness); if above, alpha should shrink.
        #   Only log_alpha should receive gradients.
        raise NotImplementedError("Task 3d: temperature_loss()")

    def soft_update(self):
        """Move every target critic parameter a small step (cfg["tau"]) toward the critic."""
        # TODO (Task 3e): Polyak averaging. Do it in place, without gradients.
        raise NotImplementedError("Task 3e: soft_update()")

    def update(self, offline, online):
        """All learning done after one environment step. Returns a dict of numbers to log."""
        # TODO (Task 3f): the update-to-data loop.
        #   1. cfg["utd_ratio"] times: sample a fresh symmetric batch, take one
        #      critic optimizer step, then soft-update the target critic.
        #   2. Once: take one actor optimizer step and one temperature optimizer
        #      step (use the last batch).
        # Keep the names `critic_loss`, `actor_loss` for the returned log.
        raise NotImplementedError("Task 3f: update()")
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "alpha": self.alpha.item()}


def train(demos):
    """Called by train.py. Online interaction loop (provided). Returns the actor."""
    cfg = CONFIG
    env = PushEnv(seed=2)
    offline = ReplayBuffer.from_demos(demos)
    online = ReplayBuffer(OBS_DIM, ACT_DIM, capacity=cfg["total_steps"])
    agent = RLPD(cfg)

    obs, ep_return, ep_successes, log = env.reset(), 0.0, [], {}
    for step in range(1, cfg["total_steps"] + 1):
        action = agent.actor.act(obs)                     # stochastic: explores
        next_obs, reward, terminated, truncated, info = env.step(action)
        online.add(obs, action, reward, next_obs, float(terminated))
        obs, ep_return = next_obs, ep_return + reward
        if terminated or truncated:
            ep_successes.append(info["success"])
            obs, ep_return = env.reset(), 0.0

        if len(online) >= cfg["batch_size"]:
            log = agent.update(offline, online)

        if step % cfg["eval_every"] == 0:
            result = evaluate(lambda o: agent.actor.act(o, deterministic=True), cfg["eval_episodes"])
            recent = np.mean(ep_successes[-20:]) if ep_successes else 0.0
            print(f"step {step:6d}  train success (last 20 eps) {recent:.2f}  "
                  f"eval success {result['success_rate']:.2f}  eval return {result['mean_return']:7.2f}  "
                  + "  ".join(f"{k} {v:.3f}" for k, v in log.items()), flush=True)
    return agent.actor
