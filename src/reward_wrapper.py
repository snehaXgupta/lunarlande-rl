import gymnasium as gym
import numpy as np

VARIANTS = ["baseline", "time_penalty", "hover_hack", "fixed"]


class RewardWrapper(gym.Wrapper):
    """Sits between the game and PPO and changes the reward."""

    def __init__(self, env, variant="baseline", gamma=0.999):
        super().__init__(env)
        assert variant in VARIANTS, f"unknown variant: {variant}"
        self.variant = variant
        self.gamma = gamma
        self.prev_phi = 0.0

    @staticmethod
    def _speed(obs):
        return float(np.sqrt(obs[2] ** 2 + obs[3] ** 2))

    def _phi(self, obs):
        # "how calm is the rocket": higher = more upright and slower
        return -(abs(obs[4]) + self._speed(obs))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_phi = self._phi(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["raw_reward"] = reward

        if self.variant == "time_penalty":
            reward -= 0.05

        elif self.variant == "hover_hack":
            # pays for SITTING in a nice state -> hovering beats landing
            if abs(obs[4]) < 0.2 and self._speed(obs) < 0.5:
                reward += 1.0

        elif self.variant == "fixed":
            # pays for IMPROVING (change between frames) + a small fee per frame
            phi = self._phi(obs)
            reward += 10.0 * (self.gamma * phi - self.prev_phi)
            reward -= 0.05
            self.prev_phi = phi

        return obs, reward, terminated, truncated, info