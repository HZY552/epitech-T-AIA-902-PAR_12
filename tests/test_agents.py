import numpy as np
import pytest

from src.agents import (
    BaseAgent,
    DQNAgent,
    MonteCarloAgent,
    QLearningAgent,
    RandomAgent,
    SARSAAgent,
)


STATE_SIZE = 500
ACTION_SIZE = 6


def _tabular_agents():
    return [
        QLearningAgent(STATE_SIZE, ACTION_SIZE),
        SARSAAgent(STATE_SIZE, ACTION_SIZE),
        MonteCarloAgent(STATE_SIZE, ACTION_SIZE),
    ]


@pytest.mark.parametrize("agent", _tabular_agents())
def test_tabular_agent_action_in_range(agent):
    for state in (0, 100, 499):
        action = agent.act(state)
        assert isinstance(action, (int, np.integer))
        assert 0 <= action < ACTION_SIZE


@pytest.mark.parametrize("agent", _tabular_agents())
def test_tabular_qtable_shape(agent):
    assert agent.q_table.shape == (STATE_SIZE, ACTION_SIZE)


def test_random_agent_no_learning():
    agent = RandomAgent(STATE_SIZE, ACTION_SIZE, seed=0)
    agent.learn(0, 0, 0.0, 1, False)  # must not raise


def test_q_learning_updates_qtable():
    agent = QLearningAgent(STATE_SIZE, ACTION_SIZE, learning_rate=0.5, epsilon=0.0)
    s, a = 10, 2
    before = agent.q_table[s, a]
    agent.learn(s, a, 1.0, 11, False)
    after = agent.q_table[s, a]
    assert after != before


def test_sarsa_uses_chosen_next_action():
    agent = SARSAAgent(STATE_SIZE, ACTION_SIZE, learning_rate=0.5, epsilon=0.0)
    agent.q_table[1, 3] = 5.0
    agent.learn(0, 0, 1.0, 1, False)
    # next_action should now be the argmax of state 1, which is 3
    assert agent._next_action == 3


def test_monte_carlo_only_updates_on_done():
    agent = MonteCarloAgent(STATE_SIZE, ACTION_SIZE, epsilon=0.0)
    agent.learn(0, 0, 1.0, 1, False)
    assert (agent.q_table == 0).all()
    agent.learn(1, 1, 2.0, 2, True)
    assert not (agent.q_table == 0).all()


def test_epsilon_decay_clamped():
    agent = QLearningAgent(
        STATE_SIZE, ACTION_SIZE, epsilon=0.02, epsilon_decay=0.5, epsilon_min=0.05
    )
    agent.learn(0, 0, 0.0, 1, True)
    assert agent.epsilon == pytest.approx(0.05)


def test_dqn_runs_one_step():
    agent = DQNAgent(STATE_SIZE, ACTION_SIZE, device="cpu", min_buffer=2, batch_size=2)
    a = agent.act(0)
    assert 0 <= a < ACTION_SIZE
    agent.learn(0, a, -1.0, 1, False)
    agent.learn(1, a, -1.0, 2, False)
    agent.learn(2, a, 20.0, 3, True)
    assert len(agent.buffer) == 3
