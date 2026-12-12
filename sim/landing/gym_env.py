"""Gymnasium wrapper around LandingSim, for RL libraries."""
import gymnasium as gym
import numpy as np

from landing.simulator import LandingSim, load_config


class LandingEnv(gym.Env):
    """Action: thrust vector / max thrust. Observation: [position, velocity, mass, time], SI."""

    metadata = {"render_modes": []}

    def __init__(self, scenario="wind_5", config=None):
        self.sim = LandingSim(config or load_config(), scenario)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (8,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self._observation(self.sim.reset(self.np_random)), {}

    def step(self, action):
        observation, done = self.sim.step(np.asarray(action) * self.sim.vehicle["thrust_max"])
        info = self.sim.metrics() if done else {}
        # shortcut: sparse reward, 1 for a successful landing; shape it when RL training starts.
        reward = float(info.get("success", False))
        return self._observation(observation), reward, self.sim.landed, done and not self.sim.landed, info

    def _observation(self, measured):
        return np.append(measured, self.sim.time).astype(np.float32)
