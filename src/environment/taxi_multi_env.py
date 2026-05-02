"""Bonus extension: Taxi-v3 with 2 passengers, each with own origin and destination.

Same 5x5 grid and 4 fixed locations (R, G, Y, B) as Taxi-v3. The taxi must
pick up two passengers (one at a time) and drop each one at their destination.

State layout (encoded as a single int in [0, state_size)):
    state = encode(taxi_row, taxi_col,
                   p1_status, p2_status,
                   p1_origin, p1_dest,
                   p2_origin, p2_dest)
where status ∈ {0=at_origin, 1=in_taxi, 2=delivered}.

Actions: 0=South, 1=North, 2=East, 3=West, 4=Pickup, 5=Dropoff.

Reward: -1 per step, -10 illegal pickup/dropoff, +20 per successful dropoff.
Episode terminates when both passengers are delivered (max +40 - travel cost).
"""
from __future__ import annotations

import numpy as np


GRID_SIZE = 5
N_LOCATIONS = 4
LOCATION_COORDS = [(0, 0), (0, 4), (4, 0), (4, 3)]  # R, G, Y, B
LOCATION_NAMES = ["R", "G", "Y", "B"]

STATUS_AT_ORIGIN = 0
STATUS_IN_TAXI = 1
STATUS_DELIVERED = 2

# State factor sizes, in encoding order (innermost first).
_FACTORS = [GRID_SIZE, GRID_SIZE, 3, 3, N_LOCATIONS, N_LOCATIONS, N_LOCATIONS, N_LOCATIONS]
STATE_SIZE = int(np.prod(_FACTORS))   # 25 * 9 * 256 = 57 600
ACTION_SIZE = 6
ACTION_NAMES = ["South", "North", "East", "West", "Pickup", "Dropoff"]


def encode(taxi_row, taxi_col, p1_status, p2_status,
           p1_origin, p1_dest, p2_origin, p2_dest) -> int:
    s = taxi_row
    s = s * GRID_SIZE + taxi_col
    s = s * 3 + p1_status
    s = s * 3 + p2_status
    s = s * N_LOCATIONS + p1_origin
    s = s * N_LOCATIONS + p1_dest
    s = s * N_LOCATIONS + p2_origin
    s = s * N_LOCATIONS + p2_dest
    return s


def decode(state: int) -> dict:
    p2_dest = state % N_LOCATIONS; state //= N_LOCATIONS
    p2_origin = state % N_LOCATIONS; state //= N_LOCATIONS
    p1_dest = state % N_LOCATIONS; state //= N_LOCATIONS
    p1_origin = state % N_LOCATIONS; state //= N_LOCATIONS
    p2_status = state % 3; state //= 3
    p1_status = state % 3; state //= 3
    taxi_col = state % GRID_SIZE; state //= GRID_SIZE
    taxi_row = state
    return {
        "taxi_row": taxi_row, "taxi_col": taxi_col,
        "p1_status": p1_status, "p2_status": p2_status,
        "p1_origin": p1_origin, "p1_dest": p1_dest,
        "p2_origin": p2_origin, "p2_dest": p2_dest,
    }


class TaxiMultiEnv:
    """Bonus 2-passenger Taxi environment, same Trainer-compatible interface."""

    state_size = STATE_SIZE
    action_size = ACTION_SIZE
    LOCATION_NAMES = LOCATION_NAMES
    LOCATION_COORDS = LOCATION_COORDS

    def __init__(
        self,
        render_mode: str | None = None,
        reward_mode: str = "default",
        gamma: float = 0.99,
        seed: int | None = None,
    ):
        self.render_mode = render_mode  # placeholder, no graphical render
        self.reward_mode = reward_mode
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

        self.taxi_row = 0
        self.taxi_col = 0
        self.p1_status = STATUS_AT_ORIGIN
        self.p2_status = STATUS_AT_ORIGIN
        self.p1_origin = 0
        self.p1_dest = 0
        self.p2_origin = 0
        self.p2_dest = 0
        self._last_state: int | None = None

    # ---- Gym-style API expected by Trainer -------------------------------------------------

    def reset(self, seed: int | None = None) -> tuple[int, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.taxi_row = int(self.rng.integers(GRID_SIZE))
        self.taxi_col = int(self.rng.integers(GRID_SIZE))

        # p1 origin != p1 dest
        self.p1_origin = int(self.rng.integers(N_LOCATIONS))
        self.p1_dest = int(self.rng.integers(N_LOCATIONS))
        while self.p1_dest == self.p1_origin:
            self.p1_dest = int(self.rng.integers(N_LOCATIONS))

        # p2 origin != p2 dest
        self.p2_origin = int(self.rng.integers(N_LOCATIONS))
        self.p2_dest = int(self.rng.integers(N_LOCATIONS))
        while self.p2_dest == self.p2_origin:
            self.p2_dest = int(self.rng.integers(N_LOCATIONS))

        self.p1_status = STATUS_AT_ORIGIN
        self.p2_status = STATUS_AT_ORIGIN
        state = self._encode()
        self._last_state = state
        return state, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        reward = -1.0
        terminated = False

        if action == 0 and self.taxi_row < GRID_SIZE - 1:    # South
            self.taxi_row += 1
        elif action == 1 and self.taxi_row > 0:              # North
            self.taxi_row -= 1
        elif action == 2 and self.taxi_col < GRID_SIZE - 1:  # East
            self.taxi_col += 1
        elif action == 3 and self.taxi_col > 0:              # West
            self.taxi_col -= 1
        elif action == 4:                                    # Pickup
            reward = self._try_pickup(reward)
        elif action == 5:                                    # Dropoff
            reward, terminated = self._try_dropoff(reward)

        next_state = self._encode()

        if self.reward_mode == "shaped" and self._last_state is not None:
            phi_s = self._potential(self._last_state)
            phi_sp = 0.0 if terminated else self._potential(next_state)
            reward = reward + self.gamma * phi_sp - phi_s

        self._last_state = next_state
        return next_state, reward, terminated, False, {}

    def render(self):
        d = decode(self._last_state if self._last_state is not None else self._encode())
        grid = [["." for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        for i, (r, c) in enumerate(LOCATION_COORDS):
            grid[r][c] = LOCATION_NAMES[i]
        grid[d["taxi_row"]][d["taxi_col"]] = "T"
        out = "\n".join(" ".join(row) for row in grid)
        out += (f"\n  p1: status={d['p1_status']} origin={LOCATION_NAMES[d['p1_origin']]} "
                f"dest={LOCATION_NAMES[d['p1_dest']]}\n"
                f"  p2: status={d['p2_status']} origin={LOCATION_NAMES[d['p2_origin']]} "
                f"dest={LOCATION_NAMES[d['p2_dest']]}")
        print(out)

    def close(self):
        pass

    # ---- Internals -------------------------------------------------------------------------

    def _encode(self) -> int:
        return encode(
            self.taxi_row, self.taxi_col,
            self.p1_status, self.p2_status,
            self.p1_origin, self.p1_dest,
            self.p2_origin, self.p2_dest,
        )

    def _carrying(self) -> int | None:
        if self.p1_status == STATUS_IN_TAXI:
            return 1
        if self.p2_status == STATUS_IN_TAXI:
            return 2
        return None

    def _try_pickup(self, base_reward: float) -> float:
        if self._carrying() is not None:
            return -10.0
        here = (self.taxi_row, self.taxi_col)
        if (self.p1_status == STATUS_AT_ORIGIN
                and LOCATION_COORDS[self.p1_origin] == here):
            self.p1_status = STATUS_IN_TAXI
            return base_reward
        if (self.p2_status == STATUS_AT_ORIGIN
                and LOCATION_COORDS[self.p2_origin] == here):
            self.p2_status = STATUS_IN_TAXI
            return base_reward
        return -10.0

    def _try_dropoff(self, base_reward: float) -> tuple[float, bool]:
        carrying = self._carrying()
        if carrying is None:
            return -10.0, False
        here = (self.taxi_row, self.taxi_col)
        if carrying == 1 and LOCATION_COORDS[self.p1_dest] == here:
            self.p1_status = STATUS_DELIVERED
            done = self.p2_status == STATUS_DELIVERED
            return 20.0, done
        if carrying == 2 and LOCATION_COORDS[self.p2_dest] == here:
            self.p2_status = STATUS_DELIVERED
            done = self.p1_status == STATUS_DELIVERED
            return 20.0, done
        return -10.0, False

    def _potential(self, state: int) -> float:
        d = decode(state)
        taxi = (d["taxi_row"], d["taxi_col"])
        # Sub-goal: if carrying, the carried passenger's destination;
        # else the closest non-delivered passenger's origin.
        if d["p1_status"] == STATUS_IN_TAXI:
            tgt = LOCATION_COORDS[d["p1_dest"]]
            return -float(abs(taxi[0] - tgt[0]) + abs(taxi[1] - tgt[1]))
        if d["p2_status"] == STATUS_IN_TAXI:
            tgt = LOCATION_COORDS[d["p2_dest"]]
            return -float(abs(taxi[0] - tgt[0]) + abs(taxi[1] - tgt[1]))

        candidates = []
        if d["p1_status"] == STATUS_AT_ORIGIN:
            candidates.append(LOCATION_COORDS[d["p1_origin"]])
        if d["p2_status"] == STATUS_AT_ORIGIN:
            candidates.append(LOCATION_COORDS[d["p2_origin"]])
        if not candidates:
            return 0.0
        d_min = min(abs(taxi[0] - t[0]) + abs(taxi[1] - t[1]) for t in candidates)
        return -float(d_min)
