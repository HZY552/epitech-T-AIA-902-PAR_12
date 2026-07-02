"""Tests for TrainingService."""

import json
import time

from src.web.training_service import TrainingService


def _minimal_config(algorithm: str = "random", n_episodes: int = 5) -> dict:
    return {
        "algorithm": algorithm,
        "n_episodes": n_episodes,
        "max_steps": 100,
        "reward_mode": "default",
        "gamma": 0.99,
        "learning_rate": 0.1,
        "epsilon": 1.0,
        "epsilon_decay": 0.995,
        "epsilon_min": 0.01,
        "dqn_learning_rate": 5e-4,
        "dqn_hidden_dim": 128,
        "dqn_batch_size": 64,
        "dqn_buffer_size": 50000,
        "dqn_min_buffer": 1000,
        "dqn_target_update": 500,
        "dqn_train_freq": 1,
        "device": "cpu",
    }


def test_start_training_returns_run_id():
    svc = TrainingService()
    run_id = svc.start_training(_minimal_config("random", n_episodes=3))
    assert isinstance(run_id, str)
    assert len(run_id) > 0
    # Wait for training to finish
    time.sleep(2)
    summary = svc.get_summary(run_id)
    assert summary is not None
    assert summary["episodes_completed"] == 3
    assert "mean_reward" in summary
    assert "mean_steps" in summary
    assert "success_rate" in summary


def test_is_running_property():
    svc = TrainingService()
    assert svc.is_running is False
    svc.start_training(_minimal_config("random", n_episodes=100))
    assert svc.is_running is True
    svc.stop_training()
    time.sleep(1)
    assert svc.is_running is False


def test_start_training_conflict_if_already_running():
    svc = TrainingService()
    svc.start_training(_minimal_config("random", n_episodes=1000))
    try:
        svc.start_training(_minimal_config("random", n_episodes=5))
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        pass
    svc.stop_training()
    time.sleep(1)


def test_stop_training():
    svc = TrainingService()
    svc.start_training(_minimal_config("random", n_episodes=10000))
    svc.stop_training()
    time.sleep(1)
    assert svc.is_running is False


def test_get_progress_yields_events():
    svc = TrainingService()
    run_id = svc.start_training(_minimal_config("random", n_episodes=3))
    events = []
    for raw in svc.get_progress(run_id):
        assert raw.startswith("data: ")
        assert raw.endswith("\n\n")
        json_str = raw[len("data: "):].strip()
        event = json.loads(json_str)
        events.append(event)
        if event["type"] in ("done", "stopped"):
            break
    assert len(events) > 0
    assert events[-1]["type"] in ("done", "stopped")


def test_q_learning_training():
    """Verify Q-Learning actually improves over random."""
    svc = TrainingService()
    run_id = svc.start_training(
        _minimal_config("q-learning", n_episodes=500)
    )
    time.sleep(3)
    summary = svc.get_summary(run_id)
    assert summary is not None
    assert summary["episodes_completed"] == 500
    # Q-Learning with 500 episodes should be better than random (-775)
    assert summary["mean_reward"] > -775
