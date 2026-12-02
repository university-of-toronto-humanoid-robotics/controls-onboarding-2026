"""
Task 1: Behaviour Cloning (BC). THIS IS YOUR FILE.

Behaviour cloning treats imitation as plain supervised learning: the demos are a
dataset of (observation, action) pairs, and the policy is a network trained to
predict the demonstrator's action from the observation.

Fill in the functions marked TODO:
    1a  bc_loss()    how wrong is the policy on a minibatch of demo pairs?
    1b  train_bc()   the training loop: sample minibatches, take gradient steps.

Run it with  `python train.py bc`.  DAgger (Task 2) reuses train_bc(), so get
this working first.

Useful things from common.py:
    DeterministicPolicy   policy(obs_batch) -> action_batch in [-1, 1] (a torch tensor)
    to_tensor(x)          numpy array -> float32 torch tensor
"""

import torch

from common import DeterministicPolicy, to_tensor
from env import ACT_DIM, OBS_DIM

CONFIG = dict(
    steps=20_000,            # gradient steps
    batch_size=256,
    lr=1e-3,
    only_successful=False,   # train only on demos that reached the goal? (see "Think about" in the README)
)


def bc_loss(policy, obs, actions):
    """Loss of `policy` on a minibatch.

    obs:     (B, OBS_DIM) tensor of observations from the demos
    actions: (B, ACT_DIM) tensor of the actions the demonstrator took there
    returns: a scalar tensor. Lower must mean the policy's actions are closer to
             the demonstrator's.
    """
    # TODO (Task 1a): run the policy on the observations and compare its actions
    # with the demonstrator's. Actions are continuous vectors, so use a standard
    # regression loss, averaged over the batch.
    raise NotImplementedError("Task 1a: bc_loss()")


def train_bc(policy, obs, actions, steps=CONFIG["steps"], batch_size=CONFIG["batch_size"],
             lr=CONFIG["lr"], log_every=5000):
    """Fit `policy` to the dataset (obs, actions) by minibatch gradient descent.

    obs:     (N, OBS_DIM) numpy array
    actions: (N, ACT_DIM) numpy array
    returns: the trained policy
    """
    obs, actions = to_tensor(obs), to_tensor(actions)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    for step in range(1, steps + 1):
        # TODO (Task 1b): one training step.
        #   1. Pick `batch_size` random rows of the dataset (the same rows from obs and actions).
        #   2. Compute the loss on them with bc_loss().
        #   3. Clear old gradients, backpropagate, and let the optimizer update the weights.
        # Keep the loss in a variable called `loss` so it can be printed below.
        raise NotImplementedError("Task 1b: train_bc()")

        if step % log_every == 0:
            print(f"  bc step {step:6d}   loss {loss.item():.4f}")
    return policy


def train(demos):
    """Called by train.py. Returns the trained policy."""
    obs, actions = demos["obs"], demos["action"]
    if CONFIG["only_successful"]:
        keep = demos["episode_success"][demos["episode"]]
        obs, actions = obs[keep], actions[keep]
        print(f"Training only on successful demos: {len(obs)} transitions")
    policy = DeterministicPolicy(OBS_DIM, ACT_DIM)
    return train_bc(policy, obs, actions)
