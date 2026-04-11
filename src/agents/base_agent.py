from abc import ABC, abstractmethod


class BaseAgent(ABC):
    """Abstract base class for all RL agents."""

    def __init__(self, state_size: int, action_size: int):
        self.state_size = state_size
        self.action_size = action_size

    @abstractmethod
    def act(self, state: int) -> int:
        """Select an action given the current state."""

    @abstractmethod
    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool):
        """Update the agent from a single transition."""

    @abstractmethod
    def save(self, path: str):
        """Save the trained model/Q-table to disk."""

    @abstractmethod
    def load(self, path: str):
        """Load a trained model/Q-table from disk."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the agent's display name."""
