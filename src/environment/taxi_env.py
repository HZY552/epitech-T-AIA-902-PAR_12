import gymnasium as gym


class TaxiEnvironment:
    """Wrapper around the Gymnasium Taxi-v3 environment."""

    LOCATION_NAMES = ["Red (R)", "Green (G)", "Yellow (Y)", "Blue (B)"]

    def __init__(self, render_mode: str | None = None):
        self.env = gym.make("Taxi-v3", render_mode=render_mode)
        self.state_size = self.env.observation_space.n  # 500
        self.action_size = self.env.action_space.n      # 6

    def reset(self) -> tuple[int, dict]:
        """Reset the environment and return (state, info)."""
        return self.env.reset()

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        """Take an action and return (state, reward, terminated, truncated, info)."""
        return self.env.step(action)

    def render(self):
        """Render the current state."""
        return self.env.render()

    def close(self):
        """Close the environment."""
        self.env.close()

    @staticmethod
    def decode_state(state: int) -> dict:
        """Decode a state integer into its components.

        Returns a dict with taxi_row, taxi_col, passenger_loc, destination.
        """
        dest = state % 4
        state //= 4
        passenger = state % 5
        state //= 5
        col = state % 5
        row = state // 5
        return {
            "taxi_row": row,
            "taxi_col": col,
            "passenger_loc": passenger,
            "destination": dest,
        }

    @staticmethod
    def action_name(action: int) -> str:
        """Return human-readable action name."""
        names = ["South", "North", "East", "West", "Pickup", "Dropoff"]
        return names[action] if 0 <= action < 6 else "Unknown"
