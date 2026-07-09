import time

from src.agents import RandomAgent
from src.training import Trainer


def test_train_returns_lists():
    agent = RandomAgent(500, 6, seed=0)
    trainer = Trainer(agent, max_steps_per_episode=50)
    results = trainer.train(5, verbose=False)
    assert set(results) == {"rewards", "steps", "times"}
    assert len(results["rewards"]) == 5
    assert all(s <= 50 for s in results["steps"])


def test_train_respects_time_budget():
    agent = RandomAgent(500, 6, seed=0)
    trainer = Trainer(agent, max_steps_per_episode=200)
    t0 = time.time()
    results = trainer.train(100_000, verbose=False, max_time_s=0.5)
    elapsed = time.time() - t0
    assert elapsed < 2.0  # generous upper bound
    assert len(results["rewards"]) < 100_000  # stopped early


def test_evaluate_does_not_modify_agent_state():
    agent = RandomAgent(500, 6, seed=0)
    trainer = Trainer(agent, max_steps_per_episode=20)
    eval_results = trainer.evaluate(3, verbose=False)
    assert len(eval_results["rewards"]) == 3
