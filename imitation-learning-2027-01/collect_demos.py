"""
Generate noisy expert demonstrations. You do not need to edit this file.

    python collect_demos.py                 # 100 noisy demos -> data/demos.npz
    python collect_demos.py --episodes 20   # fewer, faster
    python collect_demos.py --clean         # no noise (for comparison)

Saved arrays (one row per transition unless noted):
    obs, action, reward, next_obs, terminated, episode
    episode_success  (one entry per episode)
"""

import argparse
import pathlib
import time

import numpy as np

from env import PushEnv
from expert import MPPIExpert, NoisyExpert


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--out", default="data/demos.npz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--clean", action="store_true", help="no noise: perfect demos")
    p.add_argument("--diversity", type=float, default=1.0, help="weight of the trajectory diversity reward")
    args = p.parse_args()

    env = PushEnv(seed=args.seed)
    expert = MPPIExpert(env, diversity_weight=args.diversity, seed=args.seed)
    demo = expert if args.clean else NoisyExpert(expert, seed=args.seed)

    rows = {k: [] for k in ("obs", "action", "reward", "next_obs", "terminated", "episode")}
    successes, start = [], time.time()
    for ep in range(args.episodes):
        obs = env.reset()
        demo.reset(env)
        while True:
            action = demo.act(env)
            next_obs, reward, terminated, truncated, info = env.step(action)
            expert.record(env)
            for k, v in zip(rows, (obs, action, reward, next_obs, terminated, ep)):
                rows[k].append(v)
            obs = next_obs
            if terminated or truncated:
                break
        expert.finish_episode()
        successes.append(info["success"])
        print(f"demo {ep + 1:3d}/{args.episodes}  steps {env.t:2d}  success {info['success']}  "
              f"(running success rate {np.mean(successes):.2f}, {time.time() - start:.0f} s)", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.array(v, dtype=np.float32) for k, v in rows.items()}
    arrays["episode"] = arrays["episode"].astype(np.int64)
    np.savez(out, **arrays, episode_success=np.array(successes))
    print(f"\nSaved {len(arrays['obs'])} transitions from {args.episodes} demos to {out}. "
          f"Demo success rate: {np.mean(successes):.2f}")


if __name__ == "__main__":
    main()
