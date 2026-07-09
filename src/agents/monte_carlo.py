import os
import pickle
from collections import defaultdict

import numpy as np

from .base_agent import BaseAgent


class MonteCarloAgent(BaseAgent):
    """First-visit Monte Carlo control with epsilon-greedy policy.

    Trajectories are accumulated step-by-step and the Q-table is only updated
    when the episode terminates, using incremental averaging of returns.
    """

    def __init__(
        self,
        state_size: int,
        action_size: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01,
    ):
        super().__init__(state_size, action_size)
        self.q_table = np.zeros((state_size, action_size))
        self.returns_count = np.zeros((state_size, action_size), dtype=np.int64)
        self.lr = learning_rate  # ignored (kept for CLI compatibility)
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self._trajectory: list[tuple[int, int, float]] = []

    @property
    def name(self) -> str:
        return "Monte Carlo (first-visit)"

    def act(self, state: int) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)
        return int(np.argmax(self.q_table[state, :]))

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool):
        self._trajectory.append((state, action, reward))

        if not done:
            return

        # Episode ended -> update from collected trajectory using first-visit MC.
        first_seen: dict[tuple[int, int], int] = {}
        for t, (s, a, _) in enumerate(self._trajectory):
            key = (s, a)
            if key not in first_seen:
                first_seen[key] = t

        g = 0.0
        returns_at_t = [0.0] * len(self._trajectory)
        for t in range(len(self._trajectory) - 1, -1, -1):
            _, _, r = self._trajectory[t]
            g = r + self.gamma * g
            returns_at_t[t] = g

        for (s, a), t in first_seen.items():
            self.returns_count[s, a] += 1
            n = self.returns_count[s, a]
            self.q_table[s, a] += (returns_at_t[t] - self.q_table[s, a]) / n

        self._trajectory.clear()
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"q_table": self.q_table, "returns_count": self.returns_count}, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.returns_count = data["returns_count"]
