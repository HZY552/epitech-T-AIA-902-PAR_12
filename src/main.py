import argparse
import sys

from src.agents import (
    RandomAgent,
    QLearningAgent,
    SARSAAgent,
    MonteCarloAgent,
    DQNAgent,
)
from src.environment import TaxiEnvironment
from src.reporting import generate_report
from src.training import Trainer
from src.utils import Config


AVAILABLE_ALGORITHMS = {
    "random": "Random (Brute-force)",
    "q-learning": "Tabular Q-Learning",
    "sarsa": "SARSA",
    "monte-carlo": "Monte Carlo (first-visit)",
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
        "--reward-mode",
        choices=["default", "shaped"],
        default="default",
        help="Reward function: 'default' uses Taxi-v3 native, 'shaped' adds Manhattan-distance potential.",
    )
    parser.add_argument(
        "--render-mode",
        choices=["auto", "human", "ansi"],
        default="auto",
        help="Rendering for displayed episodes: 'human' (pygame window), 'ansi' (terminal), or 'auto' (pygame if DISPLAY set, else ansi).",
    )
    parser.add_argument(
        "--step-delay",
        type=float,
        default=0.4,
        help="Seconds between steps when displaying episodes (default: 0.4).",
    )
    parser.add_argument(
        "--time-budget",
        type=float,
        default=None,
        help="Wall-clock seconds budget for training; when set, training stops at the budget regardless of --train-episodes.",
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

    # DQN-specific hyperparameters
    dqn_group = parser.add_argument_group("DQN hyperparameters")
    dqn_group.add_argument("--dqn-lr", type=float, help="DQN learning rate (Adam)")
    dqn_group.add_argument("--hidden-dim", type=int, help="Hidden layer dimension")
    dqn_group.add_argument("--batch-size", type=int, help="Replay batch size")
    dqn_group.add_argument("--buffer-size", type=int, help="Replay buffer capacity")
    dqn_group.add_argument("--min-buffer", type=int, help="Min transitions before training")
    dqn_group.add_argument("--target-update", type=int, help="Gradient steps between target sync")
    dqn_group.add_argument("--train-freq", type=int, help="Gradient steps per env step")
    dqn_group.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
        help="Torch device for DQN. Default: auto (detects CUDA -> Apple MPS -> CPU; "
        "AMD GPUs via the ROCm build of PyTorch expose the CUDA API).",
    )

    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate a self-contained interactive HTML report after evaluation "
        "(written to results/reports/)",
    )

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
    config.reward_mode = args.reward_mode
    config.render_mode = args.render_mode
    config.step_delay = args.step_delay
    config.time_budget = args.time_budget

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

    if args.dqn_lr is not None:
        config.dqn_learning_rate = args.dqn_lr
    if args.hidden_dim is not None:
        config.dqn_hidden_dim = args.hidden_dim
    if args.batch_size is not None:
        config.dqn_batch_size = args.batch_size
    if args.buffer_size is not None:
        config.dqn_buffer_size = args.buffer_size
    if args.min_buffer is not None:
        config.dqn_min_buffer = args.min_buffer
    if args.target_update is not None:
        config.dqn_target_update = args.target_update
    if args.train_freq is not None:
        config.dqn_train_freq = args.train_freq
    config.device = args.device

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
    elif config.algorithm == "sarsa":
        return SARSAAgent(
            state_size,
            action_size,
            learning_rate=config.learning_rate,
            discount_factor=config.discount_factor,
            epsilon=config.epsilon,
            epsilon_decay=config.epsilon_decay,
            epsilon_min=config.epsilon_min,
        )
    elif config.algorithm == "monte-carlo":
        return MonteCarloAgent(
            state_size,
            action_size,
            learning_rate=config.learning_rate,
            discount_factor=config.discount_factor,
            epsilon=config.epsilon,
            epsilon_decay=config.epsilon_decay,
            epsilon_min=config.epsilon_min,
        )
    elif config.algorithm == "dqn":
        return DQNAgent(
            state_size,
            action_size,
            learning_rate=config.dqn_learning_rate,
            discount_factor=config.discount_factor,
            epsilon=config.epsilon,
            epsilon_decay=config.epsilon_decay,
            epsilon_min=config.epsilon_min,
            hidden_dim=config.dqn_hidden_dim,
            batch_size=config.dqn_batch_size,
            buffer_size=config.dqn_buffer_size,
            min_buffer=config.dqn_min_buffer,
            target_update=config.dqn_target_update,
            train_freq=config.dqn_train_freq,
            device=config.device,
        )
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
        lr = config.dqn_learning_rate if config.algorithm == "dqn" else config.learning_rate
        print(f"  Learning rate: {lr}")
        print(f"  Gamma        : {config.discount_factor}")
        print(f"  Epsilon      : {config.epsilon}")
        print(f"  Eps decay    : {config.epsilon_decay}")
        print(f"  Eps min      : {config.epsilon_min}")
        if config.algorithm == "dqn":
            print(f"  Hidden dim   : {config.dqn_hidden_dim}")
            print(f"  Batch size   : {config.dqn_batch_size}")
            print(f"  Buffer size  : {config.dqn_buffer_size}")
            print(f"  Target sync  : every {config.dqn_target_update} updates")
    print("=" * 50)

    # Setup environment to get state/action sizes
    env = TaxiEnvironment()
    state_size = env.state_size
    action_size = env.action_size
    env.close()

    # Create agent
    agent = create_agent(config, state_size, action_size)
    trainer = Trainer(
        agent,
        max_steps_per_episode=config.max_steps_per_episode,
        reward_mode=config.reward_mode,
        gamma=config.discount_factor,
    )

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
        budget_msg = f" (time budget {config.time_budget}s)" if config.time_budget else ""
        print(f"\n[1/3] Training {agent.name} for {config.train_episodes} episodes{budget_msg}...")
        train_results = trainer.train(
            config.train_episodes,
            verbose=config.verbose,
            max_time_s=config.time_budget,
        )
        Trainer.print_results(train_results, label=f"Training Results - {agent.name}")

        # Save model if specified
        if args.save_model:
            print(f"\n[*] Saving model to {args.save_model}...")
            agent.save(args.save_model)
    else:
        print("\n[1/3] Skipping training phase (--train-episodes 0).")
        train_results = {"rewards": [], "steps": [], "times": []}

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

    # Generate the interactive HTML report if requested
    if args.report:
        report_path = generate_report(
            algo_label=AVAILABLE_ALGORITHMS.get(config.algorithm, config.algorithm),
            config=config,
            train_results=train_results,
            eval_results=eval_results,
        )
        print(f"\n[*] Rapport HTML généré : {report_path}")

    # Display random episodes
    print(f"\n[3/3] Displaying {config.display_episodes} random episodes "
          f"(render_mode={config.render_mode}, step_delay={config.step_delay}s)...")

    # Also disable exploration for display
    if hasattr(agent, "epsilon"):
        agent.epsilon = 0

    chosen_mode = None if config.render_mode == "auto" else config.render_mode
    for i in range(config.display_episodes):
        print(f"\n--- Episode {i + 1}/{config.display_episodes} ---")
        Trainer.display_episode(
            agent,
            max_steps=config.max_steps_per_episode,
            render_mode=chosen_mode,
            step_delay=config.step_delay,
        )


if __name__ == "__main__":
    main()
