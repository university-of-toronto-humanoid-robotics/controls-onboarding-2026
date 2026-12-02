"""
The demonstrator. You do not need to edit this file (but do read it).

MPPIExpert
    Sampling-based model predictive control (MPPI). At every step it copies the
    true simulator state and imagines many short futures in its own copy of the
    simulator. Each future follows a simple hand-written push controller (the
    "prior": get behind the cube, then push it toward the goal) plus random
    perturbations. The futures are scored with a cost function, and the expert
    executes the prior's action plus the cost-weighted average perturbation.
    It is slow and it cheats (it uses the simulator as a perfect model), but it
    is a good expert.

    Trajectory diversity reward: while collecting demos the expert remembers the
    tip paths of the demos it already made, and gets a small bonus for planned
    paths that differ from them. This spreads the demos over more of the
    state space instead of repeating one stereotyped motion.

NoisyExpert
    Wraps the expert to imitate an imperfect human demonstrator. It jitters the
    actions, sometimes stalls (does nothing for a while), and sometimes heads to
    the wrong spot (for example a distractor cube) before recovering.
    The demos store the actions the NoisyExpert actually executed.
"""

import mujoco
import numpy as np

from env import CUBE_HALF, CUBES, GOAL_XY, cube_xy, physics_step, tip_xy

TIP_RADIUS = 0.015
MOVE_GAIN = 0.05   # metres of position error that map to a full action


def push_prior(tip, cube, half):
    """Hand-written push controller: get behind the cube (going around it), then push.

    Works in a frame aligned with the cube->goal direction: `along` is how far the
    tip is in front of the cube (toward the goal), `side` how far it is to the side.
    """
    u = GOAL_XY - cube
    u /= np.linalg.norm(u) + 1e-9
    n = np.array([-u[1], u[0]])
    along, side = (tip - cube) @ u, (tip - cube) @ n
    s = 1.0 if side >= 0 else -1.0
    contact = half + TIP_RADIUS
    clear = contact + 0.02
    if along < -contact + 0.01:                      # behind the cube
        if abs(side) < 0.5 * half:
            target = cube + 0.06 * u                 # lined up: push through toward the goal
        else:
            target = cube - clear * u                # slide sideways to line up
    elif abs(side) < clear:
        target = cube + s * (clear + 0.02) * n + along * u    # step out to the side first
    else:
        target = cube + s * clear * n - clear * u    # go around to the back corner
    return np.clip((target - tip) / MOVE_GAIN, -1, 1)


def goal_frame(cube0):
    """Rotation that maps world xy into a frame where +x points from the cube to the goal."""
    v = GOAL_XY - cube0
    c, s = v / (np.linalg.norm(v) + 1e-9)
    return np.array([[c, s], [-s, c]])


class MPPIExpert:
    def __init__(self, env, n_samples=32, horizon=10, noise=0.4, temperature=0.1,
                 diversity_weight=0.0, diversity_cap=0.05, seed=0):
        self.model = env.model
        self.ids = env.ids
        self.data = mujoco.MjData(self.model)   # private copy for imagined rollouts
        self.K, self.H = n_samples, horizon
        self.noise, self.lam = noise, temperature
        self.div_w, self.div_cap = diversity_weight, diversity_cap
        self.rng = np.random.default_rng(seed)
        self.archive = []                       # tip paths of previous demos (goal frame)
        self.reset()

    # -- episode bookkeeping (only matters for the diversity reward) -------

    def reset(self, env=None):
        self.path = []
        if env is not None:
            self.cube0 = cube_xy(env.data, env.ids, env.target)
            self.R = goal_frame(self.cube0)

    def record(self, env):
        """Call after each env.step while collecting a demo."""
        self.path.append(self.R @ (tip_xy(env.data, env.ids) - self.cube0))

    def finish_episode(self):
        if self.path:
            self.archive.append(np.array(self.path))
            self.archive = self.archive[-30:]

    # -- MPPI ----------------------------------------------------------------

    def act(self, env):
        m, d, ids, target = self.model, self.data, self.ids, env.target
        half = CUBE_HALF[CUBES[target]]
        others = [i for i in range(len(CUBES)) if i != target]
        others0 = [cube_xy(env.data, ids, i) for i in others]

        eps = self.rng.normal(0.0, self.noise, size=(self.K, self.H, 2))
        eps[0] = 0.0                                   # always try the plain prior
        costs = np.zeros(self.K)
        tips = np.zeros((self.K, self.H, 2))

        for k in range(self.K):
            mujoco.mj_copyData(d, m, env.data)
            for h in range(self.H):
                cube, tip = cube_xy(d, ids, target), tip_xy(d, ids)
                physics_step(m, d, ids, push_prior(tip, cube, half) + eps[k, h])
                cube, tip = cube_xy(d, ids, target), tip_xy(d, ids)
                tips[k, h] = tip
                costs[k] += 2.0 * np.linalg.norm(cube - GOAL_XY)
                costs[k] += 0.05 * np.sum(eps[k, h] ** 2)
                for i, p0 in zip(others, others0):    # do not shove the other cubes around
                    costs[k] += 3.0 * np.linalg.norm(cube_xy(d, ids, i) - p0)

        if self.div_w > 0 and self.archive:
            costs -= self.div_w * self.diversity(tips, env.t)

        spread = costs.max() - costs.min() + 1e-9   # makes the temperature scale-free
        w = np.exp(-(costs - costs.min()) / (self.lam * spread))
        w /= w.sum()
        tip, cube = tip_xy(env.data, ids), cube_xy(env.data, ids, target)
        return np.clip(push_prior(tip, cube, half) + w @ eps[:, 0], -1, 1)

    def diversity(self, tips, t):
        """Distance (capped) from each planned tip path to the closest previous demo path."""
        planned = (tips - self.cube0) @ self.R.T                  # (K, H, 2) in goal frame
        idx = np.arange(t, t + self.H)
        dists = []
        for old in self.archive:
            ref = old[np.minimum(idx, len(old) - 1)]
            dists.append(np.linalg.norm(planned - ref, axis=-1).mean(axis=1))
        return np.minimum(np.min(dists, axis=0), self.div_cap) * self.H


class NoisyExpert:
    """An imperfect demonstrator: jitter + stalls + wrong-spot excursions."""

    def __init__(self, expert, jitter=0.25, p_stall=0.03, p_wrong=0.025, seed=0):
        self.expert = expert
        self.jitter, self.p_stall, self.p_wrong = jitter, p_stall, p_wrong
        self.rng = np.random.default_rng(seed)
        self.mode, self.timer, self.spot = "expert", 0, None

    def reset(self, env):
        self.expert.reset(env)
        self.mode, self.timer = "expert", 0

    def act(self, env):
        if self.mode == "expert":
            u = self.rng.random()
            if u < self.p_stall:
                self.mode, self.timer = "stall", self.rng.integers(3, 9)
            elif u < self.p_stall + self.p_wrong:
                self.mode, self.timer = "wrong", self.rng.integers(4, 11)
                self.spot = self.wrong_spot(env)

        if self.mode == "stall":
            action = self.rng.normal(0.0, 0.05, size=2)
        elif self.mode == "wrong":
            direction = (self.spot - tip_xy(env.data, env.ids)) / MOVE_GAIN
            action = direction + self.rng.normal(0.0, self.jitter, size=2)
        else:
            action = self.expert.act(env) + self.rng.normal(0.0, self.jitter, size=2)

        if self.mode != "expert":
            self.timer -= 1
            if self.timer <= 0:
                self.mode = "expert"
        return np.clip(action, -1, 1)

    def wrong_spot(self, env):
        """Either a distractor cube or a random point on the table."""
        others = [i for i in range(len(CUBES)) if i != env.target]
        if self.rng.random() < 0.6:
            return cube_xy(env.data, env.ids, self.rng.choice(others))
        return self.rng.uniform([-0.15, -0.25], [0.25, 0.25])
