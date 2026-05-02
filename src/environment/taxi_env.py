import gymnasium as gym


class TaxiEnvironment:
    """Wrapper around the Gymnasium Taxi-v3 environment.

    Optionally applies potential-based reward shaping using Manhattan distance
    to the current sub-goal (passenger origin if not picked up, destination otherwise).
    Potential-based shaping preserves the optimal policy.
    """

    LOCATION_NAMES = ["Red (R)", "Green (G)", "Yellow (Y)", "Blue (B)"]
    LOCATION_COORDS = [(0, 0), (0, 4), (4, 0), (4, 3)]

    def __init__(
        self,
        render_mode: str | None = None,
        reward_mode: str = "default",
        gamma: float = 0.99,
    ):
        self.env = gym.make("Taxi-v3", render_mode=render_mode)
        self.state_size = self.env.observation_space.n  # 500
        self.action_size = self.env.action_space.n      # 6
        self.reward_mode = reward_mode
        self.gamma = gamma
        self._last_state: int | None = None

    def reset(self) -> tuple[int, dict]:
        state, info = self.env.reset()
        self._last_state = state
        return state, info

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        next_state, reward, terminated, truncated, info = self.env.step(action)
        if self.reward_mode == "shaped" and self._last_state is not None:
            phi_s = self._potential(self._last_state)
            phi_sp = self._potential(next_state) if not terminated else 0.0
            reward = reward + self.gamma * phi_sp - phi_s
        self._last_state = next_state
        return next_state, reward, terminated, truncated, info

    def _potential(self, state: int) -> float:
        """Negative Manhattan distance to the current sub-goal."""
        d = self.decode_state(state)
        taxi = (d["taxi_row"], d["taxi_col"])
        if d["passenger_loc"] == 4:
            target = self.LOCATION_COORDS[d["destination"]]
        else:
            target = self.LOCATION_COORDS[d["passenger_loc"]]
        return -float(abs(taxi[0] - target[0]) + abs(taxi[1] - target[1]))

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
