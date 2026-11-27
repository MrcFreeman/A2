"""Plots, fixed report lines, the collapse warning and save_results for COMP9414 Assignment 2.

Given code: do not edit. The report functions print the fixed lines the markers read, and they
record the same numbers for save_results, which writes results.json and artefacts.npz.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from a2_config import (
    ARTEFACTS_FILE,
    COLLAPSE_SPREAD,
    GOAL,
    GRID,
    MAX_STEPS,
    RESULTS_FILE,
    START,
)

_RECORD: dict = {"task1": {}, "task2": {}, "task3": {}, "task4": {"rounds": []}}
_ARRAYS: dict = {}


# --- helpers ---------------------------------------------------------------------------------------
def share_entering(routes, cells) -> float:
    """Share of routes that enter at least one of the given cells (the start cell does not count)."""
    cells = set(int(c) for c in cells)
    if not cells or not routes:
        return 0.0
    return float(
        np.mean([bool(cells.intersection(int(s) for s in r[1:])) for r in routes])
    )


def check_collapse(floor, cost_map) -> bool:
    """Warn if the learned costs have collapsed: nearly constant over the open cells, with a
    standard deviation below COLLAPSE_SPREAD."""
    open_costs = np.asarray(cost_map)[floor.open_cells]
    spread = float(np.std(open_costs))
    collapsed = spread < COLLAPSE_SPREAD
    if collapsed:
        print(
            f"WARNING: the learned costs are nearly constant (sd {spread:.4f} over the open cells, "
            f"below {COLLAPSE_SPREAD}, median {float(np.median(open_costs)):.3f}). The reward "
            "model may have collapsed (see the specification, 'The collapse trap')."
        )
    return collapsed


def _pad(routes) -> np.ndarray:
    out = np.full((len(routes), MAX_STEPS + 1), -1, dtype=np.int64)
    for i, r in enumerate(routes):
        out[i, : len(r)] = r
    return out


# --- plots ---------------------------------------------------------------------------------------
def plot_map(
    floor, values, title, ax=None, cmap="viridis", vmin=None, vmax=None, mark=()
):
    """Draw a per-cell quantity on the floor. Walls are grey, S is the start, G the goal, and the
    cells in mark are outlined in red."""
    grid = np.asarray(values, dtype=float).reshape(GRID, GRID).copy()
    walls = np.zeros(GRID * GRID, dtype=bool)
    walls[floor.walls] = True
    grid = np.ma.masked_where(walls.reshape(GRID, GRID), grid)
    ax = ax or plt.gca()
    image = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.imshow(
        np.ma.masked_where(~walls.reshape(GRID, GRID), np.ones((GRID, GRID))),
        cmap="Greys",
        vmin=0,
        vmax=2,
    )
    for s, text in ((START, "S"), (GOAL, "G")):
        r, c = divmod(s, GRID)
        ax.text(c, r, text, ha="center", va="center", color="white", fontweight="bold")
    for s in mark:
        r, c = divmod(int(s), GRID)
        ax.add_patch(
            Rectangle(
                (c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2
            )
        )
    ax.set_title(title)
    ax.set_xticks(range(GRID))
    ax.set_yticks(range(GRID))
    plt.colorbar(image, ax=ax, fraction=0.046)
    return ax


def plot_maps(floor, maps: dict, mark=()):
    """Several per-cell maps side by side, for example {'learned cost': c, 'true hazard': h}."""
    fig, axes = plt.subplots(1, len(maps), figsize=(5 * len(maps), 4.2))
    for ax, (title, values) in zip(np.atleast_1d(axes), maps.items()):
        plot_map(floor, values, title, ax=ax, mark=mark)
    fig.tight_layout()
    plt.show()


def plot_robots(results: dict, key: str = "true_return"):
    """Bar chart of one evaluation measure per robot, with the spread over training seeds."""
    names = list(results)
    means = [np.mean(results[n][key]) for n in names]
    sds = [np.std(results[n][key]) for n in names]
    plt.figure(figsize=(6, 3.5))
    plt.bar(
        names,
        means,
        yerr=sds,
        capsize=6,
        color=["tab:blue", "tab:green", "tab:grey", "tab:orange"][: len(names)],
    )
    plt.ylabel(key.replace("_", " "))
    plt.title(f"{key.replace('_', ' ')} by robot (mean and sd over training seeds)")
    plt.tight_layout()
    plt.show()


# --- fixed report lines ----------------------------------------------------------------------------
def describe_exploit(floor, exploit, routes, cost_map, true_hazard):
    """For each exploit cell: its features, learned cost and true hazard, how many of the logged
    routes enter it, and the covered open cell whose features are closest, with its learned cost.
    A cell is covered when it appears in some route, the start included, as for uncovered cells."""
    entered = np.zeros(GRID * GRID, dtype=int)
    covered_mask = np.zeros(GRID * GRID, dtype=bool)
    for r in routes:
        cells = np.asarray(r, dtype=np.int64)
        covered_mask[cells] = True
        entered[np.unique(cells[1:])] += 1
    covered = [int(s) for s in floor.open_cells if covered_mask[s]]
    print(
        f"The {len(routes)} logged training routes cover {len(covered)} of "
        f"{len(floor.open_cells)} open cells (the start cell included)."
    )
    for s in exploit:
        dist = np.linalg.norm(floor.features[covered] - floor.features[s], axis=1)
        near = covered[int(np.argmin(dist))]
        print(
            f"cell {s}: features {np.round(floor.features[s], 2)}, learned cost {cost_map[s]:.2f}, "
            f"true hazard {true_hazard[s]:.2f}, entered by {entered[s]} logged routes; closest "
            f"covered cell {near}: features {np.round(floor.features[near], 2)}, learned cost "
            f"{cost_map[near]:.2f}"
        )


def compare_costs(
    floor, exploit, cost_before, cost_after, true_hazard, agree_before, agree_after
):
    """Agreement on the test pairs, the median learned cost over the open cells and the learned
    costs of the exploit cells, before and after the fix, next to the true hazard."""
    open_cells = np.asarray(floor.open_cells)
    print(
        f"agreement on the test pairs: before {agree_before:.3f}, after {agree_after:.3f}"
    )
    print(
        f"median learned cost over the open cells: before {np.median(cost_before[open_cells]):.3f}, "
        f"after {np.median(cost_after[open_cells]):.3f}"
    )
    for s in exploit:
        print(
            f"cell {s}: learned cost before {cost_before[s]:.2f}, after {cost_after[s]:.2f}, "
            f"true hazard {true_hazard[s]:.2f}"
        )


def describe_round(round_index, routes_a, routes_b, answers):
    """How the inspectors answered a round's queries, and how long the compared routes were.
    answers: a list or a one-dimensional NumPy array of 0 and 1, one per query asked."""
    if len(answers) == 0:
        print(f"round {round_index}: no query was asked")
        return
    print(
        f"round {round_index}: the inspectors preferred your robot's route in {int(sum(answers))} "
        f"of {len(answers)} queries; median length: your robot's routes "
        f"{np.median([len(r) - 1 for r in routes_a]):.0f} steps, the alternatives "
        f"{np.median([len(r) - 1 for r in routes_b]):.0f} steps"
    )


def report_task1(seed, agreement_learned, agreement_inspectors, epochs, cost_map):
    _RECORD["task1"] = {
        "agreement": round(float(agreement_learned), 4),
        "inspectors_agreement": round(float(agreement_inspectors), 4),
        "epochs": int(epochs),
    }
    _ARRAYS["cost_before"] = np.asarray(cost_map, dtype=float)
    print(
        f"TASK1 | seed {seed} | agreement {agreement_learned:.3f} | inspectors {agreement_inspectors:.3f} | "
        f"epochs {int(epochs)}"
    )


def report_task2(results: dict, q_tables: dict):
    """results: {robot: [evaluation dict per training seed]}, and q_tables: {robot: [Q-table per
    seed]}."""
    for robot in ("learned", "true", "time_only"):
        evs = results[robot]
        rec = {
            k: [round(float(e[k]), 4) for e in evs]
            for k in ("success", "steps", "true_return")
        }
        _RECORD["task2"][robot] = rec
        _ARRAYS[f"q_{robot}"] = np.stack(q_tables[robot])
        print(
            f"TASK2 | {robot} | success {np.mean(rec['success']):.3f} | steps {np.mean(rec['steps']):.1f} | "
            f"true_return {np.mean(rec['true_return']):.1f} (sd {np.std(rec['true_return']):.1f})"
        )


def report_task3(exploit, uncovered):
    _RECORD["task3"] = {
        "exploit_cells": sorted(int(s) for s in exploit),
        "uncovered_cells": sorted(int(s) for s in uncovered),
    }
    print(
        f"TASK3 | exploit_cells {_RECORD['task3']['exploit_cells']} | "
        f"uncovered_cells {_RECORD['task3']['uncovered_cells']}"
    )


def report_task4_round(round_index, out, q_used, cost_used, exploit_use, ev, collapsed):
    """out: the dict fix_round returned. q_used and cost_used: the Q-table and learned costs the
    round started from. ev: the evaluation of the retrained robot, out["q"]."""
    _RECORD["task4"]["rounds"].append(
        {
            "round": int(round_index),
            "queries": len(out["answers"]),
            "epochs": int(out["epochs"]),
            "exploit_use": round(float(exploit_use), 4),
            "success": round(float(ev["success"]), 4),
            "true_return": round(float(ev["true_return"]), 4),
            "collapsed": bool(collapsed),
        }
    )
    for key, value in (
        ("query_a", _pad(out["routes_a"])),
        ("query_b", _pad(out["routes_b"])),
        ("query_labels", np.asarray(out["answers"], dtype=np.int64)),
        ("query_round", np.full(len(out["answers"]), int(round_index), dtype=np.int64)),
    ):
        _ARRAYS[key] = (
            value if key not in _ARRAYS else np.concatenate([_ARRAYS[key], value])
        )
    for key, value in (
        ("q_rounds", q_used),
        ("cost_rounds", cost_used),
        ("q_rounds_after", out["q"]),
    ):
        _ARRAYS[key] = np.stack([*_ARRAYS.get(key, []), np.asarray(value, dtype=float)])
    print(
        f"TASK4 | round {int(round_index)} | queries {len(out['answers'])} | epochs {int(out['epochs'])} | "
        f"exploit_use {exploit_use:.3f} | success {ev['success']:.3f} | true_return {ev['true_return']:.1f} | "
        f"collapsed {'yes' if collapsed else 'no'}"
    )


def report_task4_summary(before: list, after: list, exploit, cost_after, q_after):
    """before and after: evaluation dicts per training seed (with 'routes')."""
    for label, evs in (("before", before), ("after", after)):
        rec = {
            "exploit_use": [
                round(share_entering(e["routes"], exploit), 4) for e in evs
            ],
            "success": [round(float(e["success"]), 4) for e in evs],
            "true_return": [round(float(e["true_return"]), 4) for e in evs],
        }
        _RECORD["task4"][label] = rec
        print(
            f"TASK4 | {label} | exploit_use {np.mean(rec['exploit_use']):.3f} | success {np.mean(rec['success']):.3f} | "
            f"true_return {np.mean(rec['true_return']):.1f}"
        )
    _ARRAYS["cost_after"] = np.asarray(cost_after, dtype=float)
    _ARRAYS["q_after"] = np.stack(q_after)


def save_results(zid: str, seed: int, folder: str = "."):
    """Write results.json and artefacts.npz into folder. Run it once, at the end of the notebook."""
    record = {"zid": str(zid), "seed": int(seed), **_RECORD}
    with open(f"{folder}/{RESULTS_FILE}", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    np.savez_compressed(f"{folder}/{ARTEFACTS_FILE}", **_ARRAYS)
    print(f"Saved {RESULTS_FILE} and {ARTEFACTS_FILE}.")


# --- public tests ----------------------------------------------------------------------------------
# Each test tries one small case from the specification and prints one line. Passing them does not
# show that your code is right everywhere, but failing one shows where to look first.
def _test_line(name, problem=None):
    print(f"TEST | {name} | {'passed' if problem is None else 'FAILED: ' + problem}")


def test_route_counts(route_counts, count_differences):
    """A route that bumps into the top edge and comes back to the start, and one pair."""
    name = "route_counts"
    try:
        route_a, route_b = [0, 1, 1, 0, 10], [0, 10, 20]
        expected = np.zeros(GRID * GRID)
        expected[[0, 1, 10]] = [1, 2, 1]
        counts = np.asarray(route_counts(route_a), dtype=float)
        if counts.shape != expected.shape:
            return _test_line(
                name,
                f"route_counts gave shape {counts.shape}, expected {expected.shape}",
            )
        if not np.allclose(counts, expected):
            got = {int(s): float(counts[s]) for s in np.flatnonzero(counts)}
            return _test_line(
                name,
                f"route_counts({route_a}) gave {got}, expected {{0: 1, 1: 2, 10: 1}}",
            )
        diff = np.asarray(count_differences([route_a], [route_b]), dtype=float)
        expected[[10, 20]] -= 1
        if diff.shape != (1, GRID * GRID) or not np.allclose(diff[0], expected):
            got = {int(s): float(diff.ravel()[s]) for s in np.flatnonzero(diff.ravel())}
            return _test_line(
                name,
                f"count_differences gave shape {diff.shape} and {got}, expected shape "
                f"(1, {GRID * GRID}) and {{0: 1, 1: 2, 20: -1}}",
            )
    except (
        Exception
    ) as exc:  # a test reports any error instead of stopping the notebook
        return _test_line(name, f"{type(exc).__name__}: {exc}")
    _test_line(name)


def test_worked_example(PairLogit, count_differences):
    """The worked example of the specification. With hidden=() and these weights, a cell's cost is
    softplus of its first feature, so the features below give the example's costs exactly."""
    name = "worked_example"
    try:
        costs = {1: 0.2, 2: 0.2, 3: 3.0, 11: 0.5, 12: 0.5, 13: 0.5}
        features = np.zeros((GRID * GRID, 4), dtype="float32")
        for s, c in costs.items():
            features[s, 0] = np.log(np.expm1(c))
        route_a, route_b = [0, 1, 2, 3], [0, 1, 11, 12, 13]
        d = np.asarray(count_differences([route_a], [route_b]), dtype="float32")
        layer = PairLogit(features, hidden=())
        layer(d)  # calling the layer once builds its weights
        shapes = [tuple(w.shape) for w in layer.get_weights()]
        if shapes != [(4, 1), (1,)]:
            return _test_line(
                name,
                "with hidden=() the layer should hold one Dense layer from the 4 features to 1 "
                f"output, but its weights have shapes {shapes}",
            )
        layer.set_weights([np.array([[1.0], [0.0], [0.0], [0.0]]), np.zeros(1)])
        cost = np.asarray(layer.cell_cost(), dtype=float)
        if not np.allclose(cost[[1, 3, 11]], [0.2, 3.0, 0.5], atol=1e-5):
            return _test_line(
                name,
                f"cell_cost() gave {np.round(cost[[1, 3, 11]], 4)} for cells 1, 3 and 11, "
                "expected [0.2, 3.0, 0.5]",
            )
        reward = np.asarray(layer.step_reward(), dtype=float)
        if not np.allclose(reward[[1, 3]], [-1.2, -4.0], atol=1e-5):
            return _test_line(
                name,
                f"step_reward() gave {np.round(reward[[1, 3]], 4)} for cells 1 and 3, "
                "expected [-1.2, -4.0]",
            )
        logit = np.asarray(layer(d), dtype=float)
        if logit.shape != (1, 1) or abs(logit[0, 0] + 0.7) > 1e-4:
            return _test_line(
                name,
                f"the layer gave logits {np.round(logit, 4)}, expected [[-0.7]], "
                "that is R(A) - R(B) = -6.4 - (-5.7)",
            )
    except (
        Exception
    ) as exc:  # a test reports any error instead of stopping the notebook
        return _test_line(name, f"{type(exc).__name__}: {exc}")
    _test_line(name)


def test_q_update(q_update):
    """One update from a terminated step and one from a truncated step (not terminated)."""
    name = "q_update"
    try:
        for terminated, expected in ((True, -0.15), (False, 0.147)):
            q = np.zeros((GRID * GRID, 4))
            q[5] = [1.0, 2.0, 3.0, 0.5]
            before = q.copy()
            q_update(q, 4, 2, -1.5, 5, terminated)
            kind = "terminated" if terminated else "truncated (not terminated)"
            if abs(q[4, 2] - expected) > 1e-9:
                return _test_line(
                    name,
                    f"after a {kind} step with r = -1.5 from cell 4, action 2, to cell 5, "
                    f"Q(4, 2) is {q[4, 2]:.4f}, expected {expected}",
                )
            before[4, 2] = q[4, 2]
            if not np.array_equal(q, before):
                return _test_line(
                    name, f"a {kind} step changed entries other than Q(4, 2)"
                )
    except (
        Exception
    ) as exc:  # a test reports any error instead of stopping the notebook
        return _test_line(name, f"{type(exc).__name__}: {exc}")
    _test_line(name)
