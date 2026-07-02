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

    # DQN-specific defaults
    dqn_learning_rate: float = 5e-4
    dqn_hidden_dim: int = 128
    dqn_batch_size: int = 64
    dqn_buffer_size: int = 50_000
    dqn_min_buffer: int = 1_000
    dqn_target_update: int = 500    # gradient steps between target sync
    dqn_train_freq: int = 4         # env steps between gradient updates
    device: str = "cuda"            # "cuda" (default, also covers ROCm/AMD via HIP) or "cpu"

    # Mode
    mode: str = "user"  # "user" or "time-limited"
    algorithm: str = "random"  # "random", "q-learning", "sarsa", "monte-carlo", "dqn"
    reward_mode: str = "default"  # "default" (native Taxi-v3) or "shaped" (Manhattan potential)

    # Display
    display_episodes: int = 3
    verbose: bool = True
    render_mode: str = "auto"   # "auto", "human" (pygame window) or "ansi" (terminal)
    step_delay: float = 0.4

    # Optional wall-clock training budget (overrides train_episodes when reached).
    time_budget: float | None = None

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
            dqn_learning_rate=5e-4,
            dqn_hidden_dim=128,
            dqn_batch_size=64,
            dqn_buffer_size=50_000,
            dqn_min_buffer=1_000,
            dqn_target_update=500,
            dqn_train_freq=1,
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
