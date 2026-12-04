from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

SEED = 0

# 16 copies of the game running side by side (faster learning)
env = make_vec_env("LunarLander-v3", n_envs=16, seed=SEED)

model = PPO(
    "MlpPolicy",
    env,
    n_steps=1024,
    batch_size=64,
    n_epochs=4,
    gamma=0.999,
    gae_lambda=0.98,
    ent_coef=0.01,
    seed=SEED,
    verbose=1,
    tensorboard_log="results/tb",
)

model.learn(total_timesteps=1_000_000)
model.save("results/ppo_baseline")
print("Saved to results/ppo_baseline.zip")