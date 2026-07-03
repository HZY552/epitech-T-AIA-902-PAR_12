import os
import pickle
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .base_agent import BaseAgent


def detect_device() -> str:
    """Auto-detect the best available compute device across platforms.

    Priority: CUDA (NVIDIA, AMD ROCm) > MPS (Apple Silicon) > CPU.
    Works on Windows (CUDA), Linux (CUDA/ROCm), and macOS (MPS).
    """
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class QNetwork(nn.Module):
    def __init__(self, state_size: int, action_size: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.int64),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.int64),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent(BaseAgent):
    """Deep Q-Learning agent with replay buffer and target network."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        learning_rate: float = 5e-4,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01,
        hidden_dim: int = 128,
        batch_size: int = 64,
        buffer_size: int = 50_000,
        min_buffer: int = 1_000,
        target_update: int = 500,
        train_freq: int = 4,
        device: str = "auto",
    ):
        super().__init__(state_size, action_size)

        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.min_buffer = min_buffer
        self.target_update = target_update
        self.train_freq = train_freq

        if device == "auto":
            device = detect_device()
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "DQN requested device='cuda' but torch.cuda.is_available() is False. "
                "On AMD, install the ROCm build of PyTorch (it exposes the cuda API). "
                "On macOS with Apple Silicon, use --device mps or --device auto. "
                "Or pass --device cpu explicitly."
            )
        if device == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            print("[DQN] MPS not available, falling back to CPU")
            device = "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda":
            dev_name = torch.cuda.get_device_name(0)
        elif self.device.type == "mps":
            dev_name = "Apple Metal"
        else:
            dev_name = "CPU"
        print(f"[DQN] Using device: {self.device} ({dev_name})")

        self.policy_net = QNetwork(state_size, action_size, hidden_dim).to(self.device)
        self.target_net = QNetwork(state_size, action_size, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss()

        self.buffer = ReplayBuffer(buffer_size)
        self.step_count = 0
        self.update_count = 0

        # One-hot lookup table kept on the compute device, so per-step and
        # per-batch state encoding needs no host->device copy.
        self._eye = torch.eye(state_size, dtype=torch.float32, device=self.device)

    @property
    def name(self) -> str:
        return "Deep Q-Learning (DQN)"

    def _encode(self, states: np.ndarray | int) -> torch.Tensor:
        if isinstance(states, (int, np.integer)):
            return self._eye[int(states)].unsqueeze(0)
        idx = torch.as_tensor(states, dtype=torch.long, device=self.device)
        return self._eye.index_select(0, idx)

    def act(self, state: int) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)
        with torch.no_grad():
            q_values = self.policy_net(self._encode(state))
        return int(torch.argmax(q_values, dim=1).item())

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool):
        self.buffer.push(state, action, reward, next_state, done)
        self.step_count += 1

        if len(self.buffer) >= self.min_buffer and self.step_count % self.train_freq == 0:
            self._optimize()

        if done:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def _optimize(self):
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states_t = self._encode(states)
        next_states_t = self._encode(next_states)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        current_q = self.policy_net(states_t).gather(1, actions_t).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_states_t).max(dim=1).values
            target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.update_count += 1
        if self.update_count % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "step_count": self.step_count,
                "update_count": self.update_count,
            },
            path,
        )

    def load(self, path: str):
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        except (pickle.UnpicklingError, RuntimeError, TypeError):
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon_min)
        self.step_count = checkpoint.get("step_count", 0)
        self.update_count = checkpoint.get("update_count", 0)
