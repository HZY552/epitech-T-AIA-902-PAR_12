import os
import pickle

import numpy as np

from .base_agent import BaseAgent


class SARSAAgent(BaseAgent):
    """On-policy SARSA agent with epsilon-greedy exploration.

    Differs from Q-Learning in the target: SARSA uses Q(s', a') where a' is the
    action actually selected by the current policy at s', rather than max Q(s', .).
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
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self._next_action: int | None = None

    @property
    def name(self) -> str:
        return "SARSA"

    def _epsilon_greedy(self, state: int) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)
        return int(np.argmax(self.q_table[state, :]))

    def act(self, state: int) -> int:
        if self._next_action is not None:
            action = self._next_action
            self._next_action = None
            return action
        return self._epsilon_greedy(state)

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool):
        if done:
            target = reward
            self._next_action = None
        else:
            next_action = self._epsilon_greedy(next_state)
            target = reward + self.gamma * self.q_table[next_state, next_action]
            self._next_action = next_action

        old_value = self.q_table[state, action]
        self.q_table[state, action] = old_value + self.lr * (target - old_value)

        if done:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.q_table, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            self.q_table = pickle.load(f)
