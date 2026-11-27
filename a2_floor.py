"""The warehouse floor for COMP9414 Assignment 2 (T3 2026). Given code: do not edit.

Every floor is stored in a2_floors.npz under its seed, and your seed comes from your zID through
`zid_to_seed`. The floor holds the shelving, the four sensor readings of every cell, the inspectors'
true hazard, the logged pairs and the environment the robot moves in.

Grid conventions follow Gymnasium's FrozenLake: state s = 10 * row + column, row 0 at the top,
actions 0 left, 1 down, 2 right, 3 up.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

from a2_config import (
    ACTION_NAMES,
    BETA,
    FEATURE_NAMES,
    GOAL,
    GOAL_REWARD,
    GRID,
    MAX_STEPS,
    N_TEST_PAIRS,
    N_TRAIN_PAIRS,
    P_INTENDED,
    P_SLIP,
    QUERY_BUDGET,
    START,
    STEP_COST,
    TERM_ID,
)

N_STATES = GRID * GRID
MOVES = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
PERPENDICULAR = {0: (1, 3), 2: (1, 3), 1: (0, 2), 3: (0, 2)}
VALID_SEEDS_FILE = pathlib.Path(__file__).with_name("valid_seeds.json")
DATA_FILE = pathlib.Path(__file__).with_name("a2_floors.npz")
_STORE: dict = {}


def cell(row: int, col: int) -> int:
    return GRID * row + col


def row_col(s: int) -> tuple:
    return divmod(int(s), GRID)


def _state(s):
    """s as a state if it is a whole number from 0 to N_STATES - 1, else None."""
    if isinstance(s, (bool, np.bool_)):
        return None
    if isinstance(s, (float, np.floating)):
        if not np.isfinite(s) or not float(s).is_integer():
            return None
    elif not isinstance(s, (int, np.integer)):
        return None
    s = int(s)
    return s if 0 <= s < N_STATES else None


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _layout(gap_col: int):
    """A shelf on row 2 open at column 9, and a shelf block on rows 5 to 7 (columns 4 to 9) with a
    gap one cell wide at gap_col."""
    walls = {(2, c) for c in range(GRID - 1)}
    walls |= {(r, c) for r in range(5, 8) for c in range(4, GRID) if c != gap_col}
    move = np.zeros((N_STATES, 4), dtype=np.int64)
    for s in range(N_STATES):
        r, c = row_col(s)
        for d, (dr, dc) in MOVES.items():
            nr, nc = r + dr, c + dc
            inside = 0 <= nr < GRID and 0 <= nc < GRID
            move[s, d] = cell(nr, nc) if inside and (nr, nc) not in walls else s
    wall_cells = np.array(sorted(cell(r, c) for r, c in walls), dtype=np.int64)
    open_cells = np.array(
        [s for s in range(N_STATES) if row_col(s) not in walls], dtype=np.int64
    )
    gap = np.array([cell(r, gap_col) for r in range(5, 8)], dtype=np.int64)
    return wall_cells, open_cells, gap, move


def _floor_data(seed: int) -> dict:
    """One floor's arrays from a2_floors.npz. The file is opened once and then kept open."""
    if not _STORE:
        data = np.load(DATA_FILE, allow_pickle=False)
        _STORE["data"] = data
        _STORE["row"] = {int(s): i for i, s in enumerate(data["seeds"])}
        _STORE["gap_columns"] = data["gap_columns"]
    if seed not in _STORE["row"]:
        raise ValueError(
            f"No floor has seed {seed}. Use zid_to_seed with your zID to get your seed."
        )
    data = _STORE["data"]
    return {
        "gap_column": int(_STORE["gap_columns"][_STORE["row"][seed]]),
        "features": data[f"features_{seed}"],
        "hazard": data[f"hazard_{seed}"],
        "routes": data[f"routes_{seed}"],
        "route_lengths": data[f"route_lengths_{seed}"],
        "labels": data[f"labels_{seed}"],
    }


class Floor:
    """One student's floor, read from a2_floors.npz by its seed."""

    def __init__(self, seed: int):
        self.seed = int(seed)
        data = _floor_data(self.seed)
        self.walls, self.open_cells, self._gap, self.move = _layout(data["gap_column"])
        self.features = np.ascontiguousarray(data["features"], dtype=np.float64)
        self._hazard = np.ascontiguousarray(data["hazard"], dtype=np.float64)
        # The logged routes in order: training A and B, then test A and B. Labels: training, test.
        cells = data["routes"].tolist()
        ends = np.cumsum(data["route_lengths"], dtype=np.int64).tolist()
        routes = [cells[a:b] for a, b in zip([0] + ends[:-1], ends)]
        labels = data["labels"].astype(np.float32)
        n, m = N_TRAIN_PAIRS, N_TEST_PAIRS
        self._data = {
            "train": (routes[:n], routes[n : 2 * n], labels[:n]),
            "test": (routes[2 * n : 2 * n + m], routes[2 * n + m :], labels[n:]),
        }

    # --- evaluation only -----------------------------------------------------------------------
    def true_hazard_map(self) -> np.ndarray:
        """The inspectors' true hazard h*(s) for every cell. Use it to score robots and to train
        the Task 2 reference robot only, never for the reward model or the learned robot, or for
        choosing queries."""
        return self._hazard.copy()

    # --- environment ---------------------------------------------------------------------------
    def make_env(self, seed: int) -> "Env":
        return Env(self, seed)

    def is_valid_route(self, route) -> bool:
        """True if the route starts at the loading bay, every state is a whole number from 0 to
        N_STATES - 1, every step is a possible move, it enters the goal only at its end, and it
        is no longer than MAX_STEPS steps."""
        try:
            route = [_state(s) for s in route]
        except TypeError:  # not a sequence of states
            return False
        if (
            not route
            or None in route
            or route[0] != START
            or len(route) > MAX_STEPS + 1
            or GOAL in route[:-1]
        ):
            return False
        return all(
            b in set(self.move[a].tolist()) for a, b in zip(route[:-1], route[1:])
        )

    # --- inspectors and data -------------------------------------------------------------------
    def true_return(self, route) -> float:
        """R*(route): the sum of -(1 + h*) over the cells entered, plus the goal reward if it ends there."""
        cells = np.asarray(route[1:], dtype=np.int64)
        bonus = GOAL_REWARD if int(route[-1]) == GOAL else 0.0
        return float(-(STEP_COST + self._hazard[cells]).sum() + bonus)

    def inspector_label(self, route_a, route_b) -> int:
        """The inspectors' choice between two routes: 1 if they prefer A. The choice is random with
        P(A) = sigmoid(BETA * (R*(A) - R*(B))), but the same pair always gets the same answer."""
        key = np.asarray(
            [TERM_ID, self.seed, *route_a, -1, *route_b], dtype=np.int64
        ).tobytes()
        u = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") / 2.0**64
        diff = self.true_return(route_a) - self.true_return(route_b)
        return int(u < _sigmoid(BETA * diff))

    def comparisons(self, split: str = "train") -> dict:
        """The logged pairs: {'routes_a', 'routes_b', 'labels'} with labels 1 if A was preferred."""
        a, b, y = self._data[split]
        return {
            "routes_a": [list(r) for r in a],
            "routes_b": [list(r) for r in b],
            "labels": y.copy(),
        }

    def inspectors(self) -> "Inspectors":
        return Inspectors(self)

    # --- description -----------------------------------------------------------------------------
    def describe(self) -> None:
        print(
            f"Floor for seed {self.seed}: {GRID} x {GRID} cells, start {row_col(START)}, goal {row_col(GOAL)}"
        )
        print(f"Actions: {', '.join(f'{i} {n}' for i, n in enumerate(ACTION_NAMES))}")
        print(
            f"Moves: intended direction with probability {P_INTENDED}, each perpendicular direction with "
            f"probability {P_SLIP}. A wall or the edge leaves the robot where it is."
        )
        print(
            f"Task reward: -{STEP_COST:g} per step, +{GOAL_REWARD:g} on reaching the goal (terminated). "
            f"Truncated after {MAX_STEPS} steps."
        )
        print(
            f"Sensors per cell: {', '.join(FEATURE_NAMES)} (each between 0 and 1). Walls: {len(self.walls)} cells."
        )


class Env:
    """Gymnasium-style environment: reset() returns the start state, step(a) returns
    (next_state, task_reward, terminated, truncated, info). The task reward is -1 per step and +20 on
    reaching the goal. It does not include any hazard."""

    def __init__(self, floor: Floor, seed: int):
        self.floor = floor
        self.rng = np.random.default_rng([TERM_ID, floor.seed, 3, int(seed)])
        self.state, self.t = START, 0

    def reset(self) -> int:
        self.state, self.t = START, 0
        return self.state

    def step(self, action: int):
        u = self.rng.random()
        if u < P_INTENDED:
            d = int(action)
        else:
            d = (
                PERPENDICULAR[int(action)][0]
                if u < P_INTENDED + P_SLIP
                else PERPENDICULAR[int(action)][1]
            )
        self.state = int(self.floor.move[self.state, d])
        self.t += 1
        terminated = self.state == GOAL
        truncated = (not terminated) and self.t >= MAX_STEPS
        reward = -STEP_COST + (GOAL_REWARD if terminated else 0.0)
        return self.state, reward, terminated, truncated, {}


class Inspectors:
    """Ask the inspectors about new pairs of routes (Task 4), within the query budget."""

    def __init__(self, floor: Floor, budget: int = QUERY_BUDGET):
        self.floor, self.budget, self.used = floor, budget, 0

    def compare(self, route_a, route_b) -> int:
        if not (
            self.floor.is_valid_route(route_a) and self.floor.is_valid_route(route_b)
        ):
            raise ValueError(
                "Both routes must pass floor.is_valid_route: start at the loading bay, hold only "
                "whole-number states, follow possible moves, enter the goal only at the end, and "
                f"have at most {MAX_STEPS} steps."
            )
        if self.used >= self.budget:
            raise RuntimeError(f"Query budget of {self.budget} comparisons used up.")
        self.used += 1
        return self.floor.inspector_label(route_a, route_b)


def valid_seeds() -> list:
    return json.loads(VALID_SEEDS_FILE.read_text(encoding="utf-8"))["seeds"]


def zid_to_seed(zid: str) -> int:
    """Your floor's seed: the digits of your zID, modulo the number of validated seeds, pick a seed."""
    digits = "".join(ch for ch in str(zid) if ch.isdigit())
    if len(digits) != 7:
        raise ValueError(
            "Write your zID as z followed by seven digits, for example z0000000."
        )
    seeds = valid_seeds()
    return int(seeds[int(digits) % len(seeds)])
