"""
Task 2: DAgger (Dataset Aggregation). THIS IS YOUR FILE.

Reading: https://mlq.ai/academy/how-robots-work/imitation-learning/
Paper:   Ross, Gordon, Bagnell. "A Reduction of Imitation Learning and Structured
         Prediction to No-Regret Online Learning", AISTATS 2011. https://arxiv.org/abs/1011.0686

BC only ever sees states the demonstrator visited. When the learned policy
makes a small mistake it drifts into states that are not in the demos, makes a
bigger mistake there, and so on. DAgger fixes this by asking the expert what it
*would* have done in the states the *learner* actually visits, adding those
labelled states to the dataset, and retraining.

The expert here is the clean MPPI expert (no noise), so DAgger labels are
better than the noisy demos. Querying it is slow (it plans in a simulator), so
watch how many expert queries each iteration costs.

Fill in the functions marked TODO:
    2a  rollout_and_label()   run episodes, record visited states + expert labels
    2b  train()               the DAgger loop: mixing schedule, aggregation, retraining

Run it with  `python train.py dagger`.

Useful things:
    expert.reset(env)        call at the start of every episode
    expert.act(env)          the expert's action for env's CURRENT state (does not change env)
    policy.act(obs)          the learner's action (numpy in, numpy out)
    train_bc(policy, obs, actions)   from your bc.py
"""

import numpy as np

from bc import train_bc
from common import DeterministicPolicy, act_fn, evaluate
from env import ACT_DIM, OBS_DIM, PushEnv
from expert import MPPIExpert

CONFIG = dict(
    iterations=8,            # DAgger iterations after the initial BC policy
    episodes_per_iter=15,    # learner rollouts per iteration (each step costs one expert query)
    beta_decay=0.5,          # how quickly control is handed from the expert to the learner
    keep_demos=True,         # keep the noisy demos in the aggregated dataset?
    bc_steps=10_000,         # gradient steps each time the policy is retrained
    eval_episodes=20,
)


def rollout_and_label(env, policy, expert, beta, episodes, rng):
    """Run `episodes` episodes and label every visited state with the expert's action.

    At each step either the expert's action (with probability beta) or the
    learner's action is executed, but the state is ALWAYS labelled with the
    expert's action.

    returns: obs (M, OBS_DIM) array, expert_actions (M, ACT_DIM) array,
             success rate of these rollouts (float)
    """
    all_obs, all_labels, successes = [], [], []
    for _ in range(episodes):
        obs = env.reset()
        expert.reset(env)
        while True:
            # TODO (Task 2a): one step of a DAgger rollout.
            #   1. Ask the expert what it would do in the current state and record
            #      (obs, expert action) in all_obs / all_labels.
            #   2. Decide who actually acts this step: the expert with probability
            #      beta, otherwise the learner (use rng.random()).
            #   3. Step the environment with that action and keep the new obs.
            # Store the step's `info` so the success check below works.
            raise NotImplementedError("Task 2a: rollout_and_label()")
        successes.append(info["success"])
    return np.array(all_obs), np.array(all_labels), float(np.mean(successes))


def train(demos):
    """Called by train.py. Returns the final policy."""
    env = PushEnv(seed=1)
    expert = MPPIExpert(env, seed=1)      # clean expert, no diversity reward
    rng = np.random.default_rng(1)

    # Iteration 0 is plain BC on the demos.
    data_obs, data_act = demos["obs"], demos["action"]
    policy = train_bc(DeterministicPolicy(OBS_DIM, ACT_DIM), data_obs, data_act, steps=CONFIG["bc_steps"])
    print(f"iter 0 (BC)  eval success {evaluate(act_fn(policy), CONFIG['eval_episodes'])['success_rate']:.2f}")

    for it in range(1, CONFIG["iterations"] + 1):
        # TODO (Task 2b): one DAgger iteration.
        #   1. Choose beta for this iteration from CONFIG["beta_decay"]: the expert
        #      should be in control less and less as iterations go on.
        #   2. Collect learner rollouts labelled by the expert (rollout_and_label).
        #   3. Aggregate: add the new labelled data to everything collected so far
        #      (and decide what to do with the demos, see CONFIG["keep_demos"]).
        #   4. Retrain the policy on the aggregated dataset with train_bc().
        # Keep the names `beta`, `rollout_success`, `data_obs` and `policy` for the print below.
        raise NotImplementedError("Task 2b: DAgger loop")

        result = evaluate(act_fn(policy), CONFIG["eval_episodes"])
        print(f"iter {it}  beta {beta:.2f}  rollout success {rollout_success:.2f}  "
              f"dataset {len(data_obs)}  eval success {result['success_rate']:.2f}")
    return policy
