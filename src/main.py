import argparse
import sys

from src.agents import RandomAgent, QLearningAgent
from src.environment import TaxiEnvironment
from src.training import Trainer
from src.utils import Config


AVAILABLE_ALGORITHMS = {
    "random": "Random (Brute-force)",
    "q-learning": "Tabular Q-Learning",
    "dqn": "Deep Q-Learning (DQN)",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Taxi Driver - Solve Taxi-v3 with Reinforcement Learning",
    )
    parser.add_argument(
        "--mode",
        choices=["user", "time-limited"],
        default="user",
        help="Execution mode: 'user' for parameter tuning, 'time-limited' for optimized params (default: user)",
    )
    parser.add_argument(
        "--algorithm",
        choices=list(AVAILABLE_ALGORITHMS.keys()),
        default="random",
        help="Algorithm to use (default: random)",
    )
    parser.add_argument(
        "--train-episodes",
        type=int,
        required=True,
        help="Number of training episodes",
    )
    parser.add_argument(
        "--test-episodes",
        type=int,
        required=True,
        help="Number of testing episodes",
    )
    parser.add_argument(
        "--display",
        type=int,
        default=3,
        help="Number of episodes to display after evaluation (default: 3)",
    )
    parser.add_argument(
        "--save-model",
        type=str,
        help="Path to save the trained model/Q-table",
    )
    parser.add_argument(
        "--load-model",
        type=str,
        help="Path to load a pre-trained model/Q-table",
    )

    # User-mode hyperparameters
    user_group = parser.add_argument_group("User mode hyperparameters")
    user_group.add_argument("--lr", type=float, help="Learning rate (alpha)")
    user_group.add_argument("--gamma", type=float, help="Discount factor")
    user_group.add_argument("--epsilon", type=float, help="Initial exploration rate")
    user_group.add_argument("--epsilon-decay", type=float, help="Epsilon decay rate")
    user_group.add_argument("--epsilon-min", type=float, help="Minimum epsilon")

    return parser


def build_config(args: argparse.Namespace) -> Config:
    """Build a Config from parsed CLI arguments."""
    if args.mode == "time-limited":
        config = Config.optimized()
    else:
        config = Config()

    config.mode = args.mode
    config.algorithm = args.algorithm
    config.train_episodes = args.train_episodes
    config.test_episodes = args.test_episodes
    config.display_episodes = args.display

    # Override with user-provided hyperparameters
    if args.lr is not None:
        config.learning_rate = args.lr
    if args.gamma is not None:
        config.discount_factor = args.gamma
    if args.epsilon is not None:
        config.epsilon = args.epsilon
    if args.epsilon_decay is not None:
        config.epsilon_decay = args.epsilon_decay
    if args.epsilon_min is not None:
        config.epsilon_min = args.epsilon_min

    return config


def create_agent(config: Config, state_size: int, action_size: int):
    """Instantiate the agent based on config."""
    if config.algorithm == "random":
        return RandomAgent(state_size, action_size)
    elif config.algorithm == "q-learning":
        return QLearningAgent(
            state_size,
            action_size,
            learning_rate=config.learning_rate,
            discount_factor=config.discount_factor,
            epsilon=config.epsilon,
            epsilon_decay=config.epsilon_decay,
            epsilon_min=config.epsilon_min,
        )
    elif config.algorithm == "dqn":
        # Will be implemented in Part 3
        print("Error: DQN agent not yet implemented. Use --algorithm random.")
        sys.exit(1)
    else:
        print(f"Error: Unknown algorithm '{config.algorithm}'")
        sys.exit(1)


def main():
    parser = build_parser()
    args = parser.parse_args()
    config = build_config(args)

    # Print config summary
    print("\n" + "=" * 50)
    print("  TAXI DRIVER - Reinforcement Learning")
    print("=" * 50)
    print(f"  Mode         : {config.mode}")
    print(f"  Algorithm    : {AVAILABLE_ALGORITHMS.get(config.algorithm, config.algorithm)}")
    print(f"  Train ep.    : {config.train_episodes}")
    print(f"  Test ep.     : {config.test_episodes}")
    if config.mode == "user" and config.algorithm != "random":
        print(f"  Learning rate: {config.learning_rate}")
        print(f"  Gamma        : {config.discount_factor}")
        print(f"  Epsilon      : {config.epsilon}")
        print(f"  Eps decay    : {config.epsilon_decay}")
        print(f"  Eps min      : {config.epsilon_min}")
    print("=" * 50)

    # Setup environment to get state/action sizes
    env = TaxiEnvironment()
    state_size = env.state_size
    action_size = env.action_size
    env.close()

    # Create agent
    agent = create_agent(config, state_size, action_size)
    trainer = Trainer(agent, max_steps_per_episode=config.max_steps_per_episode)

    # Load model if specified
    if args.load_model:
        print(f"\n[*] Loading model from {args.load_model}...")
        try:
            agent.load(args.load_model)
        except FileNotFoundError:
            print(f"Error: Model file not found at {args.load_model}")
            sys.exit(1)

    # Training phase
    if config.train_episodes > 0:
        print(f"\n[1/3] Training {agent.name} for {config.train_episodes} episodes...")
        train_results = trainer.train(config.train_episodes, verbose=config.verbose)
        Trainer.print_results(train_results, label=f"Training Results - {agent.name}")

        # Save model if specified
        if args.save_model:
            print(f"\n[*] Saving model to {args.save_model}...")
            agent.save(args.save_model)
    else:
        print("\n[1/3] Skipping training phase (--train-episodes 0).")

    # Evaluation phase
    print(f"\n[2/3] Evaluating {agent.name} for {config.test_episodes} episodes...")
    
    # Disable exploration for evaluation
    old_epsilon = getattr(agent, "epsilon", 0)
    if hasattr(agent, "epsilon"):
        agent.epsilon = 0

    eval_results = trainer.evaluate(config.test_episodes, verbose=config.verbose)
    Trainer.print_results(eval_results, label=f"Evaluation Results - {agent.name}")

    # Restore epsilon for display/potential further use
    if hasattr(agent, "epsilon"):
        agent.epsilon = old_epsilon

    # Display random episodes
    print(f"\n[3/3] Displaying {config.display_episodes} random episodes...")
    
    # Also disable exploration for display
    if hasattr(agent, "epsilon"):
        agent.epsilon = 0
    for i in range(config.display_episodes):
        print(f"\n--- Episode {i + 1}/{config.display_episodes} ---")
        Trainer.display_episode(agent, max_steps=config.max_steps_per_episode)


if __name__ == "__main__":
    main()
