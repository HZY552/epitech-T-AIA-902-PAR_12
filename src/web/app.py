"""Flask web dashboard for the Taxi-v3 RL project.

Run from project root:
    python -m src.web.app
"""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request, Response

from src.web.training_service import TrainingService, ALGORITHM_MAP


# Single shared training service instance
_training_service = TrainingService()


# Algorithm parameter schemas for the frontend
ALGORITHM_SCHEMAS = {
    "random": {
        "name": "Random (Brute-force)",
        "params": [],
    },
    "q-learning": {
        "name": "Tabular Q-Learning",
        "params": [
            {"key": "learning_rate", "label": "Learning Rate (α)", "type": "range",
             "min": 0.01, "max": 0.5, "step": 0.01, "default": 0.1},
            {"key": "gamma", "label": "Discount Factor (γ)", "type": "range",
             "min": 0.8, "max": 0.999, "step": 0.001, "default": 0.99},
            {"key": "epsilon", "label": "Initial Epsilon", "type": "range",
             "min": 0.0, "max": 1.0, "step": 0.01, "default": 1.0},
            {"key": "epsilon_decay", "label": "Epsilon Decay", "type": "range",
             "min": 0.9, "max": 0.9999, "step": 0.0001, "default": 0.995},
            {"key": "epsilon_min", "label": "Min Epsilon", "type": "range",
             "min": 0.0, "max": 0.3, "step": 0.01, "default": 0.01},
        ],
    },
    "sarsa": {
        "name": "SARSA",
        "params": [
            {"key": "learning_rate", "label": "Learning Rate (α)", "type": "range",
             "min": 0.01, "max": 0.5, "step": 0.01, "default": 0.1},
            {"key": "gamma", "label": "Discount Factor (γ)", "type": "range",
             "min": 0.8, "max": 0.999, "step": 0.001, "default": 0.99},
            {"key": "epsilon", "label": "Initial Epsilon", "type": "range",
             "min": 0.0, "max": 1.0, "step": 0.01, "default": 1.0},
            {"key": "epsilon_decay", "label": "Epsilon Decay", "type": "range",
             "min": 0.9, "max": 0.9999, "step": 0.0001, "default": 0.995},
            {"key": "epsilon_min", "label": "Min Epsilon", "type": "range",
             "min": 0.0, "max": 0.3, "step": 0.01, "default": 0.01},
        ],
    },
    "monte-carlo": {
        "name": "Monte Carlo (first-visit)",
        "params": [
            {"key": "gamma", "label": "Discount Factor (γ)", "type": "range",
             "min": 0.8, "max": 0.999, "step": 0.001, "default": 0.99},
            {"key": "epsilon", "label": "Initial Epsilon", "type": "range",
             "min": 0.0, "max": 1.0, "step": 0.01, "default": 1.0},
            {"key": "epsilon_decay", "label": "Epsilon Decay", "type": "range",
             "min": 0.9, "max": 0.9999, "step": 0.0001, "default": 0.995},
            {"key": "epsilon_min", "label": "Min Epsilon", "type": "range",
             "min": 0.0, "max": 0.3, "step": 0.01, "default": 0.01},
        ],
    },
    "dqn": {
        "name": "Deep Q-Learning (DQN)",
        "params": [
            {"key": "device", "label": "Compute Device", "type": "select",
             "options": [
                 {"value": "auto", "label": "Auto (GPU if available)"},
                 {"value": "cuda", "label": "GPU (CUDA)"},
                 {"value": "mps", "label": "Apple Metal (MPS)"},
                 {"value": "cpu", "label": "CPU"},
             ], "default": "auto"},
            {"key": "dqn_learning_rate", "label": "DQN Learning Rate", "type": "range",
             "min": 0.00001, "max": 0.01, "step": 0.00001, "default": 0.0005},
            {"key": "dqn_hidden_dim", "label": "Hidden Dimension", "type": "range",
             "min": 32, "max": 256, "step": 32, "default": 128},
            {"key": "dqn_batch_size", "label": "Batch Size", "type": "range",
             "min": 16, "max": 256, "step": 16, "default": 64},
            {"key": "dqn_buffer_size", "label": "Buffer Size", "type": "range",
             "min": 1000, "max": 100000, "step": 1000, "default": 50000},
            {"key": "dqn_target_update", "label": "Target Update Freq", "type": "range",
             "min": 100, "max": 2000, "step": 100, "default": 500},
            {"key": "dqn_train_freq", "label": "Train Every N Steps", "type": "range",
             "min": 1, "max": 8, "step": 1, "default": 4},
            {"key": "gamma", "label": "Discount Factor (γ)", "type": "range",
             "min": 0.8, "max": 0.999, "step": 0.001, "default": 0.99},
            {"key": "epsilon", "label": "Initial Epsilon", "type": "range",
             "min": 0.0, "max": 1.0, "step": 0.01, "default": 1.0},
            {"key": "epsilon_decay", "label": "Epsilon Decay", "type": "range",
             "min": 0.9, "max": 0.9999, "step": 0.0001, "default": 0.995},
            {"key": "epsilon_min", "label": "Min Epsilon", "type": "range",
             "min": 0.0, "max": 0.3, "step": 0.01, "default": 0.01},
        ],
    },
}

# Default config values for all agents (sent to TrainingService)
DEFAULT_CONFIG = {
    "algorithm": "random",
    "n_episodes": 1000,
    "max_steps": 500,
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
    "dqn_train_freq": 4,
    "device": "auto",
}


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config["SECRET_KEY"] = "taxi-rl-dashboard"

    @app.route("/api/health")
    def health():
        return jsonify({"status": "ok"})

    @app.route("/")
    def dashboard():
        return render_template("dashboard.html")

    @app.route("/api/algorithms")
    def algorithms():
        return jsonify(ALGORITHM_SCHEMAS)

    @app.route("/api/train", methods=["POST"])
    def start_training():
        body = request.get_json()
        if not body or "algorithm" not in body:
            return jsonify({"error": "Missing 'algorithm' field"}), 400

        config = dict(DEFAULT_CONFIG)
        config.update(body)

        try:
            run_id = _training_service.start_training(config)
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 409

        return jsonify({"run_id": run_id})

    @app.route("/api/progress/<run_id>")
    def progress(run_id: str):
        def generate():
            for event in _training_service.get_progress(run_id):
                yield event
        return Response(
            generate(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @app.route("/api/stop", methods=["POST"])
    def stop_training():
        _training_service.stop_training()
        return jsonify({"status": "stopped"})

    @app.route("/api/training-status")
    def training_status():
        return jsonify({"is_running": _training_service.is_running})

    # --- Save model endpoint (for dashboard save button) ---
    @app.route("/api/save-model", methods=["POST"])
    def api_save_model():
        agent = _training_service.last_agent
        algorithm = _training_service.last_algorithm

        if agent is None:
            return jsonify({"error": "No trained model available"}), 400

        from src.web.model_registry import ModelRegistry
        registry = ModelRegistry()
        path = registry.save_model(agent, algorithm)

        return jsonify({"saved": True, "path": path, "algorithm": algorithm})

    # --- Models API ---
    from src.web.model_registry import ModelRegistry

    _registry = ModelRegistry()

    @app.route("/api/models")
    def api_list_models():
        return jsonify(_registry.list_models())

    @app.route("/api/evaluate", methods=["POST"])
    def api_evaluate():
        body = request.get_json()
        if not body or "model_path" not in body or "algorithm" not in body:
            return jsonify({"error": "Missing model_path or algorithm"}), 400

        n_episodes = body.get("n_episodes", 50)
        try:
            result = _registry.evaluate_model(
                body["model_path"],
                body["algorithm"],
                n_episodes,
            )
        except Exception as e:
            return jsonify({"error": str(e)}), 500

        # For tabular agents, include Q-table data for heatmap
        q_table_data = None
        if body["algorithm"] in ("q-learning", "sarsa", "monte-carlo"):
            try:
                agent = _registry.load_model(body["model_path"], body["algorithm"])
                q_table = agent.q_table
                q_table_data = {
                    "shape": list(q_table.shape),
                    "data": q_table.tolist(),
                }
            except Exception:
                pass  # Q-table optional, skip if loading fails

        return jsonify({
            "rewards": result["rewards"],
            "steps": result["steps"],
            "summary": result["summary"],
            "q_table": q_table_data,
        })

    # --- Compare API ---
    @app.route("/api/compare", methods=["POST"])
    def api_compare():
        body = request.get_json()
        if not body or "algorithms" not in body:
            return jsonify({"error": "Missing 'algorithms' field"}), 400

        from src.web.training_service import _build_agent, _build_env
        from src.web.training_service import _compute_summary
        import time as _time

        algorithms = body["algorithms"]
        n_episodes = body.get("n_episodes", 500)
        max_steps = body.get("max_steps", 500)
        reward_mode = body.get("reward_mode", "default")

        results = {}

        for algo in algorithms:
            config = dict(DEFAULT_CONFIG)
            config["algorithm"] = algo
            config["n_episodes"] = n_episodes
            config["max_steps"] = max_steps
            config["reward_mode"] = reward_mode

            env = _build_env(config)
            agent = _build_agent(config, env.state_size, env.action_size)

            train_rewards = []
            train_steps = []
            t0 = _time.time()

            for ep in range(n_episodes):
                state, _ = env.reset()
                total_reward = 0.0
                step = 0
                for step in range(max_steps):
                    action = agent.act(state)
                    next_state, reward, done, truncated, _ = env.step(action)
                    agent.learn(state, action, reward, next_state, done)
                    total_reward += reward
                    state = next_state
                    if done or truncated:
                        break
                train_rewards.append(round(total_reward, 2))
                train_steps.append(step + 1)

            train_time = _time.time() - t0

            if hasattr(agent, "epsilon"):
                agent.epsilon = 0.0

            eval_rewards = []
            eval_steps = []
            for _ in range(50):
                state, _ = env.reset()
                total_reward = 0.0
                step = 0
                for step in range(max_steps):
                    action = agent.act(state)
                    next_state, reward, done, truncated, _ = env.step(action)
                    total_reward += reward
                    state = next_state
                    if done or truncated:
                        break
                eval_rewards.append(round(total_reward, 2))
                eval_steps.append(step + 1)

            env.close()

            results[algo] = {
                "train_rewards": train_rewards,
                "eval_rewards": eval_rewards,
                "train_steps": train_steps,
                "eval_steps": eval_steps,
                "summary": _compute_summary(
                    eval_rewards, eval_steps, train_time, False
                ),
            }

        return jsonify(results)

    # --- Grid Search API ---
    @app.route("/api/grid-search", methods=["POST"])
    def api_grid_search():
        body = request.get_json()
        if not body:
            return jsonify({"error": "Missing body"}), 400

        import numpy as np
        from src.agents.q_learning import QLearningAgent
        from src.environment.taxi_env import TaxiEnvironment

        alpha_min = body.get("alpha_min", 0.05)
        alpha_max = body.get("alpha_max", 0.5)
        alpha_steps = body.get("alpha_steps", 4)
        gamma_min = body.get("gamma_min", 0.9)
        gamma_max = body.get("gamma_max", 0.99)
        gamma_steps = body.get("gamma_steps", 3)
        n_episodes = body.get("n_episodes", 300)
        max_steps = body.get("max_steps", 500)

        alphas = np.linspace(alpha_min, alpha_max, alpha_steps).tolist()
        gammas = np.linspace(gamma_min, gamma_max, gamma_steps).tolist()

        results = []
        reward_grid = []

        for alpha in alphas:
            row = []
            for gamma in gammas:
                env = TaxiEnvironment()
                agent = QLearningAgent(
                    env.state_size, env.action_size,
                    learning_rate=alpha,
                    discount_factor=gamma,
                    epsilon=1.0,
                    epsilon_decay=0.995,
                    epsilon_min=0.01,
                )

                for _ in range(n_episodes):
                    state, _ = env.reset()
                    for step in range(max_steps):
                        action = agent.act(state)
                        next_state, reward, done, truncated, _ = env.step(action)
                        agent.learn(state, action, reward, next_state, done)
                        state = next_state
                        if done or truncated:
                            break

                agent.epsilon = 0.0
                eval_rewards = []
                eval_steps = []
                for _ in range(50):
                    state, _ = env.reset()
                    total_reward = 0.0
                    step = 0
                    for step in range(max_steps):
                        action = agent.act(state)
                        next_state, reward, done, truncated, _ = env.step(action)
                        total_reward += reward
                        state = next_state
                        if done or truncated:
                            break
                    eval_rewards.append(total_reward)
                    eval_steps.append(step + 1)

                env.close()

                mean_reward = float(np.mean(eval_rewards))
                mean_steps = float(np.mean(eval_steps))
                success_rate = float(np.mean(np.array(eval_rewards) > 0))

                row.append(mean_reward)
                results.append({
                    "alpha": round(alpha, 4),
                    "gamma": round(gamma, 4),
                    "mean_reward": round(mean_reward, 2),
                    "mean_steps": round(mean_steps, 1),
                    "success_rate": round(success_rate, 4),
                })

            reward_grid.append(row)

        return jsonify({
            "alphas": [round(a, 4) for a in alphas],
            "gammas": [round(g, 4) for g in gammas],
            "reward_grid": reward_grid,
            "results": results,
        })

    # --- Playback API ---
    @app.route("/api/playback", methods=["POST"])
    def api_playback():
        body = request.get_json()
        if not body or "model_path" not in body or "algorithm" not in body:
            return jsonify({"error": "Missing model_path or algorithm"}), 400

        from src.web.episode_player import EpisodePlayer

        max_steps = body.get("max_steps", 200)

        try:
            agent = _registry.load_model(body["model_path"], body["algorithm"])
        except Exception as e:
            return jsonify({"error": str(e)}), 500

        player = EpisodePlayer()
        steps = player.play(agent, max_steps=max_steps)

        return jsonify({"steps": steps})

    # --- Page routes ---
    @app.route("/compare")
    def compare():
        return render_template("compare.html")

    @app.route("/models")
    def models_page():
        return render_template("models.html")

    @app.route("/grid-search")
    def grid_search_page():
        return render_template("grid_search.html")

    @app.route("/playback")
    def playback():
        return render_template("playback.html")

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True, threaded=True)
