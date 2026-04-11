import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Config:
    """Hyperparameters and settings for training."""

    # Training
    train_episodes: int = 10000
    test_episodes: int = 100
    max_steps_per_episode: int = 500

    # Q-Learning defaults
    learning_rate: float = 0.1
    discount_factor: float = 0.99
    epsilon: float = 1.0
    epsilon_decay: float = 0.995
    epsilon_min: float = 0.01

    # Mode
    mode: str = "user"  # "user" or "time-limited"
    algorithm: str = "random"  # "random", "q-learning", "dqn"

    # Display
    display_episodes: int = 3
    verbose: bool = True

    # Time-limited mode optimized defaults
    @staticmethod
    def optimized() -> "Config":
        """Return a Config with pre-tuned parameters for time-limited mode."""
        return Config(
            learning_rate=0.1,
            discount_factor=0.99,
            epsilon=1.0,
            epsilon_decay=0.999,
            epsilon_min=0.01,
            mode="time-limited",
        )

    def save(self, path: str):
        """Save config to JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        """Load config from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls(**data)
