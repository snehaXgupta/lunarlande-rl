import gymnasium as gym

env = gym.make("LunarLander-v3", render_mode="human")
obs, info = env.reset(seed=42)

for step in range(500):
    action = env.action_space.sample()  # random action
    obs, reward, terminated, truncated, info = env.step(action)

    if step % 20 == 0:
        print(f"step {step} | obs={obs.round(2)} | reward={reward:.2f}")

    if terminated or truncated:
        print("Episode ended, restarting")
        obs, info = env.reset()

env.close()