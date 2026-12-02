"""
Train a policy with one of the three algorithms, then evaluate it.

    python train.py bc        # Task 1, uses bc.py
    python train.py dagger    # Task 2, uses dagger.py
    python train.py rlpd      # Task 3, uses rlpd.py

The trained policy is saved to runs/<algo>.pt. Watch it with
    python watch.py --policy runs/<algo>.pt

You do not need to edit this file. Hyperparameters live in CONFIG at the top
of each algorithm file.
"""

import argparse
import pathlib
import sys
import time

import bc
import dagger
import rlpd
from common import act_fn, evaluate, load_demos, save_policy, set_seed

ALGOS = {"bc": bc.train, "dagger": dagger.train, "rlpd": rlpd.train}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("algo", choices=ALGOS)
    p.add_argument("--demos", default="data/demos.npz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=50)
    args = p.parse_args()

    if not pathlib.Path(args.demos).exists():
        sys.exit(f"No demos at {args.demos}. Run `python collect_demos.py` first.")
    set_seed(args.seed)
    demos = load_demos(args.demos)
    print(f"Loaded {len(demos['obs'])} transitions from {len(demos['episode_success'])} demos "
          f"(demo success rate {demos['episode_success'].mean():.2f})\n")

    start = time.time()
    try:
        policy = ALGOS[args.algo](demos)
    except NotImplementedError as e:
        sys.exit(f"\nNot implemented yet -> {e}")

    out = pathlib.Path("runs") / f"{args.algo}.pt"
    out.parent.mkdir(exist_ok=True)
    save_policy(policy, args.algo, out)

    result = evaluate(act_fn(policy), episodes=args.eval_episodes)
    print(f"\n[{args.algo}] trained in {time.time() - start:.0f} s, saved to {out}")
    print(f"[{args.algo}] success rate {result['success_rate']:.2f}   "
          f"mean return {result['mean_return']:.2f}   ({args.eval_episodes} evaluation episodes)")


if __name__ == "__main__":
    main()
