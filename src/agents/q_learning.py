import pickle
import numpy as np

from .base_agent import BaseAgent


class QLearningAgent(BaseAgent):
    """Tabular Q-Learning agent implementing the epsilon-greedy strategy."""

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

    @property
    def name(self) -> str:
        return "Tabular Q-Learning"

    def act(self, state: int) -> int:
        """Select an action using epsilon-greedy strategy."""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)
        return int(np.argmax(self.q_table[state, :]))

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool):
        """Update the Q-table using the Q-learning formula and decay epsilon."""
        old_value = self.q_table[state, action]
        next_max = np.max(self.q_table[next_state, :])

        # Q-learning formula: Q(s, a) = Q(s, a) + alpha * (reward + gamma * max(Q(s', a')) - Q(s, a))
        new_value = old_value + self.lr * (reward + self.gamma * next_max - old_value)
        self.q_table[state, action] = new_value

        # Decay epsilon at the end of an episode
        if done:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        """Save the Q-table to disk using pickle."""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.q_table, f)

    def load(self, path: str):
        """Load the Q-table from disk using pickle."""
        with open(path, "rb") as f:
            self.q_table = pickle.load(f)
