import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from reward_wrapper import RewardWrapper, VARIANTS

p = argparse.ArgumentParser()
p.add_argument("--variant", required=True, choices=VARIANTS)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=1_000_000)
a = p.parse_args()

env = make_vec_env(
    "LunarLander-v3", n_envs=16, seed=a.seed,
    wrapper_class=RewardWrapper, wrapper_kwargs={"variant": a.variant},
)

model = PPO(
    "MlpPolicy", env,
    n_steps=1024, batch_size=64, n_epochs=4,
    gamma=0.999, gae_lambda=0.98, ent_coef=0.01,
    seed=a.seed, verbose=1, tensorboard_log="results/tb",
)

name = f"ppo_{a.variant}_s{a.seed}"
model.learn(total_timesteps=a.steps, tb_log_name=name)
model.save(f"results/{name}")
print(f"Saved to results/{name}.zip")