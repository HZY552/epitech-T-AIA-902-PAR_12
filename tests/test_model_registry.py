"""Tests for ModelRegistry."""

import os
import tempfile

import numpy as np

from src.web.model_registry import ModelRegistry
from src.agents.q_learning import QLearningAgent
from src.agents.random_agent import RandomAgent


def test_save_and_list_q_learning_model():
    agent = QLearningAgent(500, 6)
    agent.q_table = np.random.rand(500, 6)

    with tempfile.TemporaryDirectory() as tmpdir:
        registry = ModelRegistry(models_dir=tmpdir)
        path = registry.save_model(agent, "q-learning")
        assert os.path.exists(path)

        models = registry.list_models()
        assert len(models) == 1
        assert models[0]["algorithm"] == "q-learning"
        assert "filename" in models[0]
        assert "size_kb" in models[0]


def test_load_q_learning_model():
    agent = QLearningAgent(500, 6, learning_rate=0.1)
    agent.q_table[0, 3] = 42.0  # marker value

    with tempfile.TemporaryDirectory() as tmpdir:
        registry = ModelRegistry(models_dir=tmpdir)
        path = registry.save_model(agent, "q-learning")

        loaded = registry.load_model(path, "q-learning")
        assert isinstance(loaded, QLearningAgent)
        assert loaded.q_table[0, 3] == 42.0


def test_evaluate_model():
    """A random agent's evaluation should produce reasonable results."""
    agent = RandomAgent(500, 6)

    with tempfile.TemporaryDirectory() as tmpdir:
        registry = ModelRegistry(models_dir=tmpdir)
        path = registry.save_model(agent, "random")
        result = registry.evaluate_model(path, "random", n_episodes=5)
        assert "summary" in result
        assert result["summary"]["episodes_completed"] == 5
        assert "rewards" in result
        assert len(result["rewards"]) == 5


def test_infer_algorithm_from_filename():
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = ModelRegistry(models_dir=tmpdir)

        agent = QLearningAgent(500, 6)
        path = registry.save_model(agent, "q-learning")
        filename = os.path.basename(path)

        inferred = registry.infer_algorithm(filename)
        assert inferred == "q-learning"
