"""
The cube pushing environment. You do not need to edit this file.

Each episode one of three cubes is the *target*. The robot must push that cube
onto the goal pad. The other two cubes are distractors.

    action  (2,)   in [-1, 1]. Where the tip should move in x and y, as a fraction
                   of MAX_MOVE metres. The tip height is held fixed by the servos.
    obs     (15,)  tip xy                      where the tip is on the table
                   target cube - tip   (xy)    where to go
                   goal - target cube  (xy)    where to push it
                   each cube - tip     (3 x xy) red, green, blue (to see the distractors)
                   one-hot target colour (3)   which cube is the target (sizes differ)
                   Positions are in units of OBS_SCALE metres so the numbers are around +-1.
    reward         dense: small when the tip is far from the target cube and when
                   the target cube is far from the goal, plus a bonus on success.
    terminated     the target cube is on the goal pad (success).
    truncated      MAX_STEPS control steps have passed.

The API mirrors gymnasium (reset / step) so the code should look familiar.
"""

import pathlib

import mujoco
import numpy as np

SCENE = pathlib.Path(__file__).resolve().parent / "scene.xml"

CUBES = ("red", "green", "blue")
CUBE_HALF = {"red": 0.02, "green": 0.03, "blue": 0.04}
GOAL_XY = np.array([0.22, 0.0])
GOAL_RADIUS = 0.05          # success when the target cube centre is this close to the goal (m)

CONTROL_DT = 0.1            # seconds per env step (10 Hz)
MAX_STEPS = 60              # episode length limit (6 s)
MAX_MOVE = 0.04             # metres the tip target moves for a full action
TIP_HEIGHT = 0.025          # the servos hold the tip at this height (m)
SUCCESS_BONUS = 5.0

OBS_SCALE = 0.2             # metres per observation unit
OBS_DIM = 2 + 2 + 2 + 2 * len(CUBES) + len(CUBES)
ACT_DIM = 2


# ---------------------------------------------------------------------------
# Small helpers that work on any (model, data) pair. The MPC expert uses them
# on its own copy of the simulation.
# ---------------------------------------------------------------------------

class Ids:
    """Look up the names in scene.xml once."""

    def __init__(self, model):
        self.tip = model.site("tip").id
        self.cubes = [model.body(c).id for c in CUBES]
        self.cube_qpos = [model.joint(c).qposadr[0] for c in CUBES]
        self.cube_qvel = [model.joint(c).dofadr[0] for c in CUBES]
        self.arm_qpos = [model.joint(j).qposadr[0] for j in ("yaw", "shoulder", "elbow")]
        self.act = [model.actuator(a).id for a in ("tip_x", "tip_y", "tip_z")]
        self.substeps = int(round(CONTROL_DT / model.opt.timestep))


def physics_step(model, data, ids, action):
    """Apply one action and advance the simulation by one control step."""
    action = np.clip(action, -1.0, 1.0)
    tip = data.site_xpos[ids.tip]
    data.ctrl[ids.act[0]] = tip[0] + MAX_MOVE * action[0]
    data.ctrl[ids.act[1]] = tip[1] + MAX_MOVE * action[1]
    data.ctrl[ids.act[2]] = TIP_HEIGHT
    mujoco.mj_step(model, data, nstep=ids.substeps)
    mujoco.mj_kinematics(model, data)  # refresh positions for the next observation


def tip_xy(data, ids):
    return data.site_xpos[ids.tip][:2].copy()


def cube_xy(data, ids, i):
    return data.xpos[ids.cubes[i]][:2].copy()


def compute_reward(data, ids, target):
    """Returns (reward, success)."""
    cube = cube_xy(data, ids, target)
    d_goal = np.linalg.norm(cube - GOAL_XY)
    d_tip = np.linalg.norm(tip_xy(data, ids) - cube)
    success = d_goal < GOAL_RADIUS
    reward = -d_goal - 0.5 * d_tip + (SUCCESS_BONUS if success else 0.0)
    return float(reward), bool(success)


def arm_ik(x, y, z):
    """Joint angles (yaw, shoulder, elbow) that put the tip at (x, y, z). Used only in reset()."""
    base, shoulder_h, l1, l2 = np.array([-0.35, 0.0]), 0.30, 0.4, 0.4
    dx, dy = x - base[0], y - base[1]
    yaw = np.arctan2(dy, dx)
    r, down = np.hypot(dx, dy), shoulder_h - z
    c = np.clip((r**2 + down**2 - l1**2 - l2**2) / (2 * l1 * l2), -1, 1)
    elbow = np.arccos(c)
    shoulder = np.arctan2(down, r) - np.arctan2(l2 * np.sin(elbow), l1 + l2 * np.cos(elbow))
    return yaw, shoulder, elbow


# ---------------------------------------------------------------------------
# The environment
# ---------------------------------------------------------------------------

class PushEnv:
    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    max_steps = MAX_STEPS

    def __init__(self, seed=None):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.ids = Ids(self.model)
        self.rng = np.random.default_rng(seed)
        self.target = 0
        self.t = 0

    # -- gym-style API ------------------------------------------------------

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d, ids = self.model, self.data, self.ids
        mujoco.mj_resetData(m, d)

        # Tip starts near the base side of the table.
        start = np.array([-0.20, 0.0]) + self.rng.uniform(-0.04, 0.04, size=2)
        d.qpos[ids.arm_qpos] = arm_ik(*start, TIP_HEIGHT)

        # Cubes: random, not overlapping each other, the goal or the tip.
        placed = []
        for i, name in enumerate(CUBES):
            while True:
                xy = self.rng.uniform([-0.08, -0.20], [0.10, 0.20])
                far_from_goal = np.linalg.norm(xy - GOAL_XY) > 0.14
                far_from_tip = np.linalg.norm(xy - start) > 0.10
                far_from_cubes = all(np.linalg.norm(xy - p) > 0.11 for p in placed)
                if far_from_goal and far_from_tip and far_from_cubes:
                    break
            placed.append(xy)
            a = ids.cube_qpos[i]
            d.qpos[a:a + 3] = [xy[0], xy[1], CUBE_HALF[name]]
            yaw = self.rng.uniform(-np.pi, np.pi)
            d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

        self.target = int(self.rng.integers(len(CUBES)))
        self.t = 0
        mujoco.mj_forward(m, d)
        d.ctrl[ids.act] = d.site_xpos[ids.tip]
        return self.obs()

    def step(self, action):
        physics_step(self.model, self.data, self.ids, action)
        self.t += 1
        reward, success = compute_reward(self.data, self.ids, self.target)
        terminated = success
        truncated = self.t >= MAX_STEPS
        return self.obs(), reward, terminated, truncated, {"success": success}

    def obs(self):
        d, ids = self.data, self.ids
        tip = tip_xy(d, ids)
        cubes = [cube_xy(d, ids, i) for i in range(len(CUBES))]
        target = cubes[self.target]
        parts = [tip, target - tip, GOAL_XY - target] + [c - tip for c in cubes]
        onehot = np.eye(len(CUBES))[self.target]
        return np.concatenate([np.concatenate(parts) / OBS_SCALE, onehot]).astype(np.float32)

    # -- save / restore the full simulator state (used by the MPC expert) ---

    def get_state(self):
        return {"qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy(),
                "ctrl": self.data.ctrl.copy(), "target": self.target, "t": self.t}

    def set_state(self, state):
        self.data.qpos[:] = state["qpos"]
        self.data.qvel[:] = state["qvel"]
        self.data.ctrl[:] = state["ctrl"]
        self.target, self.t = state["target"], state["t"]
        mujoco.mj_forward(self.model, self.data)
