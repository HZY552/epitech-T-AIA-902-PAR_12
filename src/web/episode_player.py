"""Episode player -- generates step-by-step data for browser playback.

Records each (state, action, reward, done) transition in an episode,
along with the decoded state for SVG rendering.
"""

from __future__ import annotations

from typing import Any

from src.agents.base_agent import BaseAgent
from src.environment.taxi_env import TaxiEnvironment


class EpisodePlayer:
    """Records an episode for browser playback."""

    def play(
        self,
        agent: BaseAgent,
        max_steps: int = 200,
        reward_mode: str = "default",
    ) -> list[dict[str, Any]]:
        """Run one episode and return per-step data.

        Returns a list of dicts, each with:
            step, state, decoded_state, action, action_name,
            reward, total_reward, done
        """
        env = TaxiEnvironment(reward_mode=reward_mode)

        original_epsilon = None
        if hasattr(agent, "epsilon"):
            original_epsilon = agent.epsilon
            agent.epsilon = 0.0

        state, _ = env.reset()
        steps_data: list[dict[str, Any]] = []
        total_reward = 0.0

        for step in range(max_steps):
            action = agent.act(state)
            next_state, reward, done, truncated, _ = env.step(action)

            total_reward += reward

            steps_data.append({
                "step": step,
                "state": int(state),
                "decoded_state": TaxiEnvironment.decode_state(state),
                "action": int(action),
                "action_name": TaxiEnvironment.action_name(action),
                "reward": round(reward, 2),
                "total_reward": round(total_reward, 2),
                "done": bool(done or truncated),
            })

            state = next_state
            if done or truncated:
                break

        if original_epsilon is not None and hasattr(agent, "epsilon"):
            agent.epsilon = original_epsilon

        env.close()
        return steps_data
