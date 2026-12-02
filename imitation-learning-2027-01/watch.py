"""
Watch the expert or a trained policy push cubes. You do not need to edit this file.

    python watch.py --expert                 # clean MPPI expert
    python watch.py --noisy-expert           # what the demos look like
    python watch.py --policy runs/bc.pt      # a policy trained with train.py

Keys: Space pause | N next episode | Esc quit.  Mouse: left-drag rotate, scroll zoom.
On macOS use plain `python`, not `mjpython`.
"""

import argparse
import time

import glfw
import mujoco
import numpy as np

from common import act_fn, load_policy
from env import CONTROL_DT, CUBES, PushEnv
from expert import MPPIExpert, NoisyExpert


class Viewer:
    def __init__(self, env, agent, title):
        self.env, self.agent = env, agent
        glfw.init()
        self.window = glfw.create_window(1200, 800, title, None, None)
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        self.cam, self.opt = mujoco.MjvCamera(), mujoco.MjvOption()
        self.cam.lookat[:] = [0.0, 0.0, 0.0]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.3, 180.0, -50.0
        self.scn = mujoco.MjvScene(env.model, maxgeom=1000)
        self.con = mujoco.MjrContext(env.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.paused, self.skip, self.last = False, False, None
        glfw.set_key_callback(self.window, self.on_key)
        glfw.set_cursor_pos_callback(self.window, self.on_mouse)
        glfw.set_scroll_callback(self.window, self.on_scroll)

    def on_key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_N:
            self.skip = True
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)

    def on_mouse(self, window, x, y):
        if self.last is not None and glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            _, h = glfw.get_window_size(window)
            mujoco.mjv_moveCamera(self.env.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                                  (x - self.last[0]) / h, (y - self.last[1]) / h, self.scn, self.cam)
        self.last = (x, y)

    def on_scroll(self, window, dx, dy):
        mujoco.mjv_moveCamera(self.env.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * dy, self.scn, self.cam)

    def render(self, text):
        viewport = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(self.window))
        mujoco.mjv_updateScene(self.env.model, self.env.data, self.opt, None, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(viewport, self.scn, self.con)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           viewport, text, None, self.con)
        glfw.swap_buffers(self.window)
        glfw.poll_events()

    def run(self):
        env, episode, successes = self.env, 0, []
        while not glfw.window_should_close(self.window):
            obs, done, info, self.skip = env.reset(), False, {"success": False}, False
            if hasattr(self.agent, "reset"):
                self.agent.reset(env)
            episode += 1
            while not glfw.window_should_close(self.window) and not self.skip:
                status = "SUCCESS" if info["success"] else ("timeout" if done else "")
                rate = f"{np.mean(successes):.2f}" if successes else "-"
                self.render(f"episode {episode}   target: {CUBES[env.target].upper()}   "
                            f"step {env.t}/{env.max_steps}   {status}\nsuccess rate so far: {rate}")
                if done:
                    time.sleep(1.0)
                    break
                if self.paused:
                    time.sleep(0.02)
                    continue
                start = time.time()
                obs, _, terminated, truncated, info = env.step(self.agent.act(obs))
                done = terminated or truncated
                if done:
                    successes.append(info["success"])
                time.sleep(max(0.0, CONTROL_DT - (time.time() - start)))
        glfw.terminate()


class ExpertAgent:
    """Adapts the expert's act(env) interface to act(obs)."""

    def __init__(self, env, expert):
        self.env, self.expert = env, expert

    def reset(self, env):
        self.expert.reset(env)

    def act(self, obs):
        return self.expert.act(self.env)


class PolicyAgent:
    def __init__(self, path):
        self.act = act_fn(load_policy(path))


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--expert", action="store_true")
    g.add_argument("--noisy-expert", action="store_true")
    g.add_argument("--policy", help="path to a .pt file saved by train.py")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    env = PushEnv(seed=args.seed)
    if args.policy:
        agent, title = PolicyAgent(args.policy), f"policy: {args.policy}"
    else:
        expert = MPPIExpert(env)
        agent = ExpertAgent(env, NoisyExpert(expert) if args.noisy_expert else expert)
        title = "noisy expert" if args.noisy_expert else "MPPI expert"
    Viewer(env, agent, title).run()


if __name__ == "__main__":
    main()
