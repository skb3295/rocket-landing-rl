import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import os
os.environ["LIBGL_DEBUG"] = "quiet"


class RocketLandingEnv(gym.Env):
    """6-DOF MuJoCo Rocket Landing Environment with gimbaled thrust."""
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, render_mode="human"):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path("src/rocket.xml")
        self.data = mujoco.MjData(self.model)

        # Observation: pos(3), vel(3), quat(4), ang_vel(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(13,),
            dtype=np.float32,
        )

        # Actions: [yaw, pitch, throttle]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        )

        self.render_mode = render_mode
        self.start_altitude = 2.1

        # Observation normalization parameters
        self.obs_mean = np.zeros(13, dtype=np.float32)
        self.obs_std = np.array(
            [20, 20, 20, 10, 10, 10, 1, 1, 1, 1, 3, 3, 3],
            dtype=np.float32,
        )
        self.success_landings = 0
        self._tot_landings = 0

    # ------------------------------------------------------------
    # Helpers
    def _quat_mul(self, q1, q2):
        """Quaternion multiplication q = q1 ⊗ q2."""
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ], dtype=np.float64)


    # ------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------
    # def reset(self, seed=None, options=None):
    #     super().reset(seed=seed)
    #     mujoco.mj_resetData(self.model, self.data)

    #     # qpos = [x,y,z, q0,q1,q2,q3, gimbal_yaw, gimbal_pitch]
    #     base_state = np.array([0, 0, self.start_altitude, 1, 0, 0, 0], dtype=np.float64)
    #     gimbal_state = np.array([0.0, 0.0], dtype=np.float64)

    #     self.data.qpos[:] = np.concatenate([base_state, gimbal_state])
    #     self.data.qvel[:] = np.zeros(self.model.nv, dtype=np.float64)

    #     mujoco.mj_forward(self.model, self.data)

    #     return self._norm_obs(), {}
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # --------------------------
        # 1. Random orientation (quaternion)
        # --------------------------
        # small tilt (±15°) for early curriculum
        max_tilt_deg = 2
        max_tilt_rad = np.deg2rad(max_tilt_deg)

        # random axis
        axis = np.random.randn(3)
        axis /= np.linalg.norm(axis) + 1e-8

        # random angle within limits
        angle = np.random.uniform(-max_tilt_rad, max_tilt_rad)

        # quaternion from axis–angle
        qw = np.cos(angle / 2)
        qx, qy, qz = axis * np.sin(angle / 2)
        random_quat = np.array([qw, qx, qy, qz], dtype=np.float64)

        # --------------------------
        # 2. Random yaw (full rotation)
        # --------------------------
        yaw_angle = np.random.uniform(0, 2 * np.pi)
        yaw_q = np.array([
            np.cos(yaw_angle / 2),
            0,
            0,
            np.sin(yaw_angle / 2)
        ], dtype=np.float64)

        # total orientation = yaw * tilt
        # order matters: world yaw first
        random_quat = self._quat_mul(yaw_q, random_quat)

        # --------------------------
        # 3. Set qpos
        # --------------------------
        base_state = np.array([0.0, 0, self.start_altitude], dtype=np.float64)

        # gimbal joints start neutral
        gimbal_state = np.array([0.0, 0.0], dtype=np.float64)

        # vertical quat
        vert_quat = np.array([1, 0, 0, 0], dtype=np.float64)

        # final qpos = position + quaternion + hinges
        self.data.qpos[:] = np.concatenate([base_state, vert_quat, gimbal_state])

        # zero initial velocities
        # add initial vertical velocity
        vertical_speed = -2.0  # m/s downward
        #np.zeros(self.model.nv, dtype=np.float64)
        self.data.qvel[:] = np.array([0.0, 0.0, vertical_speed, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        mujoco.mj_forward(self.model, self.data)

        return self._norm_obs(), {}


    # ------------------------------------------------------------
    # Step
    # ------------------------------------------------------------
    def step(self, action):
        yaw, pitch, throttle = np.clip(action, self.action_space.low, self.action_space.high)

        # Apply actuator controls
        self.data.ctrl[self.model.actuator('gimbal_yaw').id] = yaw * 0.2
        self.data.ctrl[self.model.actuator('gimbal_pitch').id] = pitch * 0.2
        self.data.ctrl[self.model.actuator('main_thrust').id] = throttle * 6000.0

        mujoco.mj_step(self.model, self.data)

        obs_raw = self._get_obs()
        reward, terminated = self._compute_reward(obs_raw)
        truncated = self.data.time > 200.0

        return self._norm_obs(), reward, terminated, truncated, {}

    # ------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------
    def _get_obs(self):
        pos = self.data.qpos[0:3]
        quat = self.data.qpos[3:7]       # correct ordering: w,x,y,z
        vel = self.data.qvel[0:3]
        ang_vel = self.data.qvel[3:6]
        
        obs = np.concatenate([pos, vel, quat, ang_vel]).astype(np.float32)
        return obs

    def _norm_obs(self):
        """Normalize ONLY for the agent, never for reward."""
        return (self._get_obs() - self.obs_mean) / (self.obs_std + 1e-8)

    # ------------------------------------------------------------
    # Reward (ALL fixed)
    # ------------------------------------------------------------
    def _compute_reward(self, obs_raw):
        pos = obs_raw[0:3]
        vel = obs_raw[3:6]
        quat = obs_raw[6:10]     # w,x,y,z
        ang_vel = obs_raw[10:13]
        effort = self.data.actuator_force[:2]
        # time reward

        altitude = pos[2]
        quat_w = quat[0]

        # --- Dense shaping ---
        reward = 0.0
        reward -= 0.9 * np.linalg.norm(pos[:2])         # horizontal displacement # !!!0.3
        reward -= 0.5 * np.linalg.norm(pos[2])         # vertical position # added after hovering
        reward -= 0.2 * np.linalg.norm(vel[:2])         # horizontal speed
        reward -= 0.5 * abs(vel[2])                     # vertical speed
        reward -= 1.0 * abs(1.0 - quat_w)               # tilt penalty # pre 0.2
        reward -= 0.2 * np.linalg.norm(ang_vel)        # angular velocity # pre 0.1
        reward -= 0.1 * np.linalg.norm(effort)       # control effort penalty hover with 0.001
        # reward += 1.0                                  # survival bonus  # for hovering


        # --- to large tilt ---
        if quat_w < 0.9:
            reward -= 3000.0
            #self._tot_landings += 1
            #print("TOO HIGH TILT!")
            return reward/1e3, False #True
        # --- Terminal conditions ---
        on_ground = altitude < 2.1 and altitude > 1.7

        if on_ground:
            vertical_speed = abs(vel[2])
            total_speed = np.linalg.norm(vel)
            reward += 1000.0 - total_speed*150.0 - vertical_speed*200.0 #- 30 * np.linalg.norm(effort) - 0.5*self.data.actuator_force[2]# added after hovering
            
            reward += 30 * quat_w # added for vertival landing
        #     return reward, True
            #if total_speed < 2.0 and vertical_speed < 1.0:
            if total_speed < 3.0 and vertical_speed < 2.0:
                reward += 10.0 - np.linalg.norm(pos[:2])     # successful soft landing
                self.success_landings += 1
                self._tot_landings += 1
                print(f"Successful landings: {self.success_landings} / {self._tot_landings} | Success rate: {self.success_landings/self._tot_landings*100:.2f}%")
                return reward/1e3, False
            # else:
            #     reward -= 500.0    # crash
            #     return reward, True
            self._tot_landings += 1

            return reward/1e3, False#True
            
        
        # --- too large altitude ---
        # if altitude > 20.0:
        #     reward -= 200.0
        #     return reward, True

        return reward/1e3, False

    # ------------------------------------------------------------
    def render(self):
        pass

    def close(self):
        pass

