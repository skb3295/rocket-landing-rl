"""
Count how many simulated landings a trained policy completes.

Run from the repository root:
    python src/landing_test.py                       # 100 landings from 12 m
    python src/landing_test.py --height 20 --runs 50
    python src/landing_test.py --plot landing.png    # also plot the first landing
"""
import argparse
import pickle

import mujoco
import numpy as np
from stable_baselines3 import PPO

# A landing counts only if every limit is met at first ground contact
# and the rocket is still upright 3 seconds later with the engine off.
MAX_VERTICAL_SPEED = 2.0   # m/s
MAX_TOTAL_SPEED = 3.0      # m/s
MAX_TILT = 3.0             # deg
PAD_RADIUS = 4.0           # m
MAX_SETTLED_TILT = 10.0    # deg
TIME_LIMIT = 30.0          # s

# Same observation scaling as RocketLandingEnv
OBS_SCALE = np.array([20] * 3 + [10] * 3 + [1] * 4 + [3] * 3, dtype=float)


def tilt_deg(quat):
    return np.degrees(np.arccos(np.clip(1 - 2 * (quat[1] ** 2 + quat[2] ** 2), -1, 1)))


def fly(model, policy, norm, rng, args):
    data = mujoco.MjData(model)
    axis = np.append(rng.normal(size=2), 0.0)
    axis /= np.linalg.norm(axis)
    half = np.deg2rad(rng.uniform(-args.tilt, args.tilt)) / 2
    x, y = rng.uniform(-args.offset, args.offset, 2)
    data.qpos[:] = [x, y, args.height, np.cos(half), *(axis * np.sin(half)), 0, 0]
    data.qvel[2] = -2.0
    mujoco.mj_forward(model, data)

    ground = {model.geom(n).id for n in ("ground", "landing_pad", "landing_pad_2")}
    ctrl = [model.actuator(n).id for n in ("gimbal_yaw", "gimbal_pitch", "main_thrust")]
    std = np.sqrt(norm.obs_rms.var + norm.epsilon)
    track = []

    while data.time < TIME_LIMIT:
        pos, vel, quat = data.qpos[:3].copy(), data.qvel[:3].copy(), data.qpos[3:7].copy()
        track.append((data.time, pos[2], vel[2], tilt_deg(quat)))
        raw = np.concatenate([pos, vel, quat, data.qvel[3:6]])
        obs = np.clip((raw / OBS_SCALE - norm.obs_rms.mean) / std, -norm.clip_obs, norm.clip_obs)
        yaw, pitch, throttle = policy.predict(obs.astype(np.float32), deterministic=True)[0]
        data.ctrl[ctrl] = [yaw * 0.2, pitch * 0.2, throttle * 6000.0]
        mujoco.mj_step(model, data)

        if any(c.geom1 in ground or c.geom2 in ground for c in data.contact[:data.ncon]):
            ok = (abs(vel[2]) < MAX_VERTICAL_SPEED and np.linalg.norm(vel) < MAX_TOTAL_SPEED
                  and tilt_deg(quat) < MAX_TILT and np.hypot(*pos[:2]) < PAD_RADIUS)
            data.ctrl[ctrl] = 0
            for _ in range(int(3.0 / model.opt.timestep)):
                mujoco.mj_step(model, data)
            ok = ok and tilt_deg(data.qpos[3:7]) < MAX_SETTLED_TILT
            return bool(ok), abs(vel[2]), np.hypot(*pos[:2]), np.array(track)
    return False, np.nan, np.nan, np.array(track)


def plot(track, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, col, label in zip(axes, (1, 2, 3), ("Height (m)", "Vertical speed (m/s)", "Tilt (deg)")):
        ax.plot(track[:, 0], track[:, col])
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(label)
        ax.grid(True)
    fig.suptitle("One simulated landing, from release to touchdown")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="landing_pre_09_vertical")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--height", type=float, default=12.0, help="start height (m)")
    p.add_argument("--tilt", type=float, default=5.0, help="max start tilt (deg)")
    p.add_argument("--offset", type=float, default=1.0, help="max start offset in x and y (m)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot", metavar="FILE")
    args = p.parse_args()

    model = mujoco.MjModel.from_xml_path("src/rocket.xml")
    policy = PPO.load(f"models/rocket_ppo_6d_{args.model}", device="cpu")
    with open(f"models/rocket_vecnorm_{args.model}.pkl", "rb") as f:
        norm = pickle.load(f)

    rng = np.random.default_rng(args.seed)
    results = [fly(model, policy, norm, rng, args) for _ in range(args.runs)]
    speed = [r[1] for r in results]
    miss = [r[2] for r in results]
    print(f"Landed {sum(r[0] for r in results)} of {args.runs}")
    if not np.all(np.isnan(speed)):
        print(f"Median touchdown speed: {np.nanmedian(speed):.2f} m/s")
        print(f"Median distance from pad center: {np.nanmedian(miss):.2f} m")
    if args.plot:
        plot(results[0][3], args.plot)


if __name__ == "__main__":
    main()
