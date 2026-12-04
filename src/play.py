import os
import sys
import gymnasium as gym
from stable_baselines3 import PPO

args = [a for a in sys.argv[1:] if not a.startswith("--")]
model_path = args[0] if args else "results/ppo_baseline"
record = "--record" in sys.argv
name = os.path.basename(model_path)

if record:
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(
        env, "clips", episode_trigger=lambda e: True, name_prefix=name
    )
else:
    env = gym.make("LunarLander-v3", render_mode="human")

model = PPO.load(model_path)

for ep in range(3):
    obs, _ = env.reset(seed=ep)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(int(action))
        done = terminated or truncated

env.close()