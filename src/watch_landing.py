"""
Watch a trained policy land the rocket in MuJoCo's 3D viewer.

Run from the main project folder:
    python src/watch_landing.py
    python src/watch_landing.py --height 20 --model landing_pre_05_vertical

On a Mac, use "mjpython" in place of "python".
Landings repeat until you close the window.
"""
import argparse
import pickle
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from landing_test import OBS_SCALE, tilt_deg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="landing_pre_09_vertical")
    p.add_argument("--height", type=float, default=12.0, help="start height (m)")
    p.add_argument("--tilt", type=float, default=5.0, help="max start tilt (deg)")
    p.add_argument("--offset", type=float, default=1.0, help="max start offset in x and y (m)")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed (0.5 = half speed)")
    args = p.parse_args()

    model = mujoco.MjModel.from_xml_path("src/rocket.xml")
    data = mujoco.MjData(model)
    policy = PPO.load(f"models/rocket_ppo_6d_{args.model}", device="cpu")
    with open(f"models/rocket_vecnorm_{args.model}.pkl", "rb") as f:
        norm = pickle.load(f)
    std = np.sqrt(norm.obs_rms.var + norm.epsilon)
    ground = {model.geom(n).id for n in ("ground", "landing_pad", "landing_pad_2")}
    ctrl = [model.actuator(n).id for n in ("gimbal_yaw", "gimbal_pitch", "main_thrust")]
    rng = np.random.default_rng()

    # Brighten the scene, which is dark by default
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.7

    def step(viewer):
        start = time.perf_counter()
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(max(0.0, model.opt.timestep / args.speed - (time.perf_counter() - start)))

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0, 0, args.height / 2]
        viewer.cam.distance = args.height * 1.8 + 6
        viewer.cam.elevation = -15

        while viewer.is_running():
            # New random start
            mujoco.mj_resetData(model, data)
            axis = np.append(rng.normal(size=2), 0.0)
            axis /= np.linalg.norm(axis)
            half = np.deg2rad(rng.uniform(-args.tilt, args.tilt)) / 2
            x, y = rng.uniform(-args.offset, args.offset, 2)
            data.qpos[:] = [x, y, args.height, np.cos(half), *(axis * np.sin(half)), 0, 0]
            data.qvel[2] = -2.0
            mujoco.mj_forward(model, data)

            # Fly until the rocket touches the ground
            while viewer.is_running() and data.time < 30:
                pos, vel, quat = data.qpos[:3].copy(), data.qvel[:3].copy(), data.qpos[3:7].copy()
                raw = np.concatenate([pos, vel, quat, data.qvel[3:6]])
                obs = np.clip((raw / OBS_SCALE - norm.obs_rms.mean) / std,
                              -norm.clip_obs, norm.clip_obs)
                yaw, pitch, throttle = policy.predict(obs.astype(np.float32), deterministic=True)[0]
                data.ctrl[ctrl] = [yaw * 0.2, pitch * 0.2, throttle * 6000.0]
                step(viewer)
                if any(c.geom1 in ground or c.geom2 in ground for c in data.contact[:data.ncon]):
                    print(f"Touchdown at {abs(vel[2]):.2f} m/s, tilt {tilt_deg(quat):.1f} deg, "
                          f"{np.hypot(*pos[:2]):.2f} m from pad center")
                    break

            # Engine off, then pause on the pad for 2 seconds
            data.ctrl[ctrl] = 0
            for _ in range(int(2.0 / model.opt.timestep)):
                if not viewer.is_running():
                    break
                step(viewer)


if __name__ == "__main__":
    main()
