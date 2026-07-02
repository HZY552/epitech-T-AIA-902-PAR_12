"""Flask web dashboard for the Taxi-v3 RL project.

Run from project root:
    python -m src.web.app
"""

from __future__ import annotations

from flask import Flask, jsonify


def create_app() -> Flask:
    """Application factory."""
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config["SECRET_KEY"] = "taxi-rl-dashboard"

    # --- Health check ---
    @app.route("/api/health")
    def health():
        return jsonify({"status": "ok"})

    return app


# Module-level app for `python -m src.web.app`
app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
