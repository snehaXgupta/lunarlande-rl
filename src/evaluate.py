import sys
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO

model_path = sys.argv[1] if len(sys.argv) > 1 else "results/ppo_baseline"
N_EPISODES = 100

model = PPO.load(model_path)
env = gym.make("LunarLander-v3")  # raw game, no wrapper

scores, lengths = [], []
for ep in range(N_EPISODES):
    obs, _ = env.reset(seed=1000 + ep)
    done, total, steps = False, 0.0, 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(int(action))
        total += reward
        steps += 1
        done = terminated or truncated
    scores.append(total)
    lengths.append(steps)

scores = np.array(scores)
print(f"Mean score: {scores.mean():.1f} +/- {scores.std():.1f}")
print(f"Success rate (>=200): {(scores >= 200).mean() * 100:.0f}%")
print(f"Mean episode length: {np.mean(lengths):.0f} frames")