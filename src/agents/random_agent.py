import random

from .base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """Brute-force baseline agent that selects actions uniformly at random."""

    def __init__(self, state_size: int, action_size: int, seed: int | None = None):
        super().__init__(state_size, action_size)
        if seed is not None:
            random.seed(seed)

    @property
    def name(self) -> str:
        return "Random (Brute-force)"

    def act(self, state: int) -> int:
        return random.randint(0, self.action_size - 1)

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool):
        pass  # no learning for brute-force

    def save(self, path: str):
        pass  # nothing to save

    def load(self, path: str):
        pass  # nothing to load
