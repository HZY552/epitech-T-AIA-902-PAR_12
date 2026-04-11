import time

from tqdm import tqdm

from src.agents.base_agent import BaseAgent
from src.environment.taxi_env import TaxiEnvironment


class Trainer:
    """Handles training and evaluation loops for any agent."""

    def __init__(self, agent: BaseAgent, max_steps_per_episode: int = 500):
        self.agent = agent
        self.max_steps = max_steps_per_episode

    def train(self, n_episodes: int, verbose: bool = True) -> dict:
        """Train the agent for n_episodes.

        Returns a dict with lists: rewards, steps, times.
        """
        env = TaxiEnvironment()
        all_rewards = []
        all_steps = []
        all_times = []

        iterator = tqdm(range(n_episodes), desc=f"Training {self.agent.name}", disable=not verbose)
        for episode in iterator:
            state, _ = env.reset()
            total_reward = 0
            steps = 0
            start = time.time()

            for _ in range(self.max_steps):
                action = self.agent.act(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                self.agent.learn(state, action, reward, next_state, terminated)
                state = next_state
                total_reward += reward
                steps += 1
                if terminated or truncated:
                    break

            elapsed = time.time() - start
            all_rewards.append(total_reward)
            all_steps.append(steps)
            all_times.append(elapsed)

            if verbose and (episode + 1) % max(1, n_episodes // 10) == 0:
                recent_r = sum(all_rewards[-100:]) / len(all_rewards[-100:])
                recent_s = sum(all_steps[-100:]) / len(all_steps[-100:])
                iterator.set_postfix(mean_reward=f"{recent_r:.1f}", mean_steps=f"{recent_s:.1f}")

        env.close()
        return {"rewards": all_rewards, "steps": all_steps, "times": all_times}

    def evaluate(self, n_episodes: int, verbose: bool = True) -> dict:
        """Evaluate the agent for n_episodes (no learning).

        Returns a dict with lists: rewards, steps, times.
        """
        env = TaxiEnvironment()
        all_rewards = []
        all_steps = []
        all_times = []

        iterator = tqdm(range(n_episodes), desc=f"Evaluating {self.agent.name}", disable=not verbose)
        for _ in iterator:
            state, _ = env.reset()
            total_reward = 0
            steps = 0
            start = time.time()

            for _ in range(self.max_steps):
                action = self.agent.act(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                state = next_state
                total_reward += reward
                steps += 1
                if terminated or truncated:
                    break

            elapsed = time.time() - start
            all_rewards.append(total_reward)
            all_steps.append(steps)
            all_times.append(elapsed)

        env.close()
        return {"rewards": all_rewards, "steps": all_steps, "times": all_times}

    @staticmethod
    def display_episode(agent: BaseAgent, max_steps: int = 500):
        """Render a single episode in the terminal."""
        env = TaxiEnvironment(render_mode="human")
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        print(f"\n--- Episode display: {agent.name} ---")
        for _ in range(max_steps):
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            state = next_state
            total_reward += reward
            steps += 1
            if terminated or truncated:
                break

        print(f"Result: {steps} steps, reward = {total_reward}")
        env.close()

    @staticmethod
    def print_results(results: dict, label: str = ""):
        """Print summary statistics from a train/evaluate result dict."""
        rewards = results["rewards"]
        steps = results["steps"]
        times = results["times"]
        n = len(rewards)

        mean_r = sum(rewards) / n
        mean_s = sum(steps) / n
        mean_t = sum(times) / n
        total_t = sum(times)

        print(f"\n{'='*50}")
        if label:
            print(f"  {label}")
        print(f"{'='*50}")
        print(f"  Episodes       : {n}")
        print(f"  Mean reward    : {mean_r:.2f}")
        print(f"  Mean steps     : {mean_s:.2f}")
        print(f"  Mean time/ep   : {mean_t*1000:.2f} ms")
        print(f"  Total time     : {total_t:.2f} s")
        print(f"{'='*50}")
