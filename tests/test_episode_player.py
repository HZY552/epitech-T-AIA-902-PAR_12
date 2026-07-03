"""Tests for EpisodePlayer."""

from src.web.episode_player import EpisodePlayer
from src.agents.random_agent import RandomAgent
from src.agents.q_learning import QLearningAgent
from src.environment.taxi_env import TaxiEnvironment


def test_play_random_agent():
    env = TaxiEnvironment()
    agent = RandomAgent(env.state_size, env.action_size)
    env.close()

    player = EpisodePlayer()
    steps = player.play(agent, max_steps=50)

    assert len(steps) > 0
    assert len(steps) <= 50

    first = steps[0]
    assert "step" in first
    assert first["step"] == 0
    assert "state" in first
    assert "decoded_state" in first
    assert "action" in first
    assert "action_name" in first
    assert "reward" in first
    assert "total_reward" in first
    assert "done" in first

    ds = first["decoded_state"]
    assert "taxi_row" in ds
    assert "taxi_col" in ds
    assert "passenger_loc" in ds
    assert "destination" in ds


def test_play_q_learning_agent():
    env = TaxiEnvironment()
    agent = QLearningAgent(env.state_size, env.action_size)
    for _ in range(100):
        state, _ = env.reset()
        for step in range(200):
            action = agent.act(state)
            next_state, reward, done, truncated, _ = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
            if done or truncated:
                break
    env.close()

    agent.epsilon = 0.0
    player = EpisodePlayer()
    steps = player.play(agent, max_steps=200)

    assert len(steps) > 0
    last = steps[-1]
    assert last["done"] is True


def test_total_reward_accumulates():
    agent = RandomAgent(500, 6)
    player = EpisodePlayer()
    steps = player.play(agent, max_steps=20)

    if len(steps) > 1:
        assert steps[1]["total_reward"] == steps[0]["total_reward"] + steps[1]["reward"]
