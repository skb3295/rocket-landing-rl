import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from rocket_env import RocketLandingEnv

# ---------------------------
# Create vectorized env
# ---------------------------
venv = make_vec_env(
    RocketLandingEnv,
    n_envs=8,
    env_kwargs={"render_mode": None}
)

# ---------------------------
# Add VecNormalize (IMPORTANT)
# ---------------------------
venv = VecNormalize(
    venv,
    norm_obs=True,        # normalize observations
    norm_reward=True,     # normalize reward RETURNS
    clip_obs=10.0
)

# Load existing normalization statistics
# env = DummyVecEnv([lambda: RocketLandingEnv()])
# venv = VecNormalize.load("models/rocket_vecnorm_landing_pre.pkl", env)
# venv = DummyVecEnv([lambda: RocketLandingEnv()])
# venv = VecNormalize.load("models/rocket_vecnorm_landing_pre_07_vertical.pkl", venv)
# # # Loading Pretrained
# model = PPO.load(
#     "models/rocket_ppo_6d_landing_pre_07_vertical",
#     env=venv,
#     device="cpu"
# )

# print("Loaded pretrained hover model.")

# ---------------------------
# PPO Agent
# ---------------------------
model = PPO(
    "MlpPolicy",
    venv,
    verbose=1,
    n_steps=4096,
    batch_size=512,
    n_epochs=10,
    gamma=0.998,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.005, #0.005,
    learning_rate=3e-4,
    target_kl=0.02,
    tensorboard_log="logs/"
)

model.learn(total_timesteps=8_000_000, progress_bar=True)

model.save("models/rocket_ppo_6d_landing_pre_10_vertical")
venv.save("models/rocket_vecnorm_landing_pre_10_vertical.pkl")  # << VERY IMPORTANT
venv.close()

print("✅ Training complete.")
