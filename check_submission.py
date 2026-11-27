"""Check the format of your Assignment 2 submission before you upload it.

Run it in the folder that holds a2.ipynb, results.json and artefacts.npz:
    python check_submission.py
It checks file names, that your code is in the cells headed "Your code", that the notebook ran
from the top in order without errors, the public tests, the style of your code cells, that every
answer cell has an answer, and the keys, types and shapes of results.json and artefacts.npz. It
does not check whether your answers are right.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import sys

import numpy as np

from a2_config import (
    ARTEFACTS_FILE,
    GRID,
    MAX_EPOCHS,
    MAX_ROUNDS,
    MAX_STEPS,
    NOTEBOOK,
    PATIENCE,
    PUBLIC_TESTS,
    QUERIES_PER_ROUND,
    QUERY_BUDGET,
    RESULTS_FILE,
    ROBOT_SEEDS,
    STYLE_IGNORE,
    STYLE_MAX_LINE,
    TASK_MARKS,
)
from a2_floor import zid_to_seed

N_STATES = GRID * GRID
N_SEEDS = len(ROBOT_SEEDS)
ROBOTS = ("learned", "true", "time_only")
TASKS = tuple(int(name.removeprefix("task")) for name in TASK_MARKS)  # 1, 2, 3, 4
REPORT_PREFIXES = ("TASK1 |", "TASK2 |", "TASK3 |", "TASK4 |")
ALLOW_PLACEHOLDER = "--allow-placeholder" in sys.argv  # staff testing only


def _unwritten(node) -> bool:
    """Whether a function still has the starter's body: at most a docstring, then only pass, ...
    or raise NotImplementedError."""
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    for stmt in body:
        if isinstance(stmt, ast.Pass) or (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is Ellipsis
        ):
            continue
        exc = getattr(stmt, "exc", None) if isinstance(stmt, ast.Raise) else None
        exc = exc.func if isinstance(exc, ast.Call) else exc
        if not (isinstance(exc, ast.Name) and exc.id == "NotImplementedError"):
            return False
    return True


def cell_functions(source: str):
    """{name: still unwritten} for every function and method a code cell defines, or None if the
    cell is not valid Python. Lines starting with % or ! (notebook commands) are left out."""
    lines = [
        "" if line.lstrip().startswith(("%", "!")) else line
        for line in source.splitlines()
    ]
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return None
    found = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[node.name] = _unwritten(node)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found[f"{node.name}.{item.name}"] = _unwritten(item)
    return found


def task_of(source: str):
    """The task N of a code cell whose first line that is not blank starts with
    "# Your code (Task N)", else None. Both checkers find the cells headed "Your code" this way."""
    for line in source.splitlines():
        if line.strip():
            match = re.match(r"# Your code \(Task (\d)\)", line.strip())
            return int(match.group(1)) if match else None
    return None


def holds_code(source: str) -> bool:
    """Whether a code cell holds code: a line that is neither blank nor a comment."""
    return any(line.strip() and not line.strip().startswith("#") for line in source.splitlines())


def first_line(source: str) -> str:
    """A cell's first line that is not blank, cut to 40 characters, to name the cell."""
    line = next((line.strip() for line in source.splitlines() if line.strip()), "")
    return line if len(line) <= 40 else line[:37] + "..."


def notebook_findings(path: pathlib.Path) -> dict:
    """What the notebook at path shows, read without running any of it. Both checkers call this
    function, so they always agree. A code cell of blank lines and comments counts as empty, and an
    empty code cell never gets an execution count. The keys:
    missing: the file does not exist. unreadable: why it cannot be read as a notebook, or None.
    no_code: {task: why} for each task with no code of the student's own, because no cell is headed
        "# Your code (Task N)" (see task_of) or every function in those cells still raises
        NotImplementedError.
    unwritten: {task: [functions]} still raising NotImplementedError in a task that has code.
    outside: {task: [functions]} left unwritten in the task's cells but written in another cell.
    not_run: the code cells holding code, other than the last, that were not run, each named by its
        first line. ran: how many code cells holding code were run.
    out_of_order: whether the cells that ran did not run in order from the top.
    errors: the errors the outputs show. missing_reports: the report-line prefixes no output shows.
    missing_tests: the public tests with no result line. failed_tests: the result lines of public
    tests that did not pass. empty_answers: the headings of answer cells with no answer."""
    found = {
        "missing": not path.exists(),
        "unreadable": None,
        "no_code": {},
        "unwritten": {},
        "outside": {},
        "not_run": [],
        "ran": 0,
        "out_of_order": False,
        "errors": [],
        "missing_reports": [],
        "missing_tests": [],
        "failed_tests": [],
        "empty_answers": [],
    }
    if found["missing"]:
        return found
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
        cells = nb["cells"]
        if not isinstance(cells, list) or not all(isinstance(c, dict) for c in cells):
            raise ValueError("its cells are not a list of cells")
    except Exception as exc:  # any damage means the notebook cannot be read
        found["unreadable"] = f"{type(exc).__name__}: {exc}"
        return found
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    # Only cells holding code must have run.
    with_code = [c for c in code_cells if holds_code("".join(c.get("source", [])))]
    found["not_run"] = [
        first_line("".join(c.get("source", [])))
        for c in with_code[:-1]
        if not isinstance(c.get("execution_count"), int)
    ]
    ran = [c["execution_count"] for c in with_code if isinstance(c.get("execution_count"), int)]
    found["ran"] = len(ran)
    found["out_of_order"] = any(b <= a for a, b in zip(ran, ran[1:]))
    # The functions of each task's cells, and those written in any cell.
    own: dict = {task: [] for task in TASKS}
    elsewhere: dict = {task: set() for task in TASKS}
    for cell in code_cells:
        source = "".join(cell.get("source", []))
        task = task_of(source)
        functions = cell_functions(source)
        if task in own:
            own[task].append(functions)
        for other in TASKS:
            if other != task and functions:
                elsewhere[other].update(n for n, unwritten in functions.items() if not unwritten)
    for task in TASKS:
        header = f"# Your code (Task {task})"
        if not own[task]:
            found["no_code"][task] = f"no cell is headed '{header}'"
            continue
        if any(f is None for f in own[task]):
            continue  # a cell that is not valid Python holds code of some kind
        functions = {n: u for f in own[task] for n, u in f.items()}
        if not any(not u or n in elsewhere[task] for n, u in functions.items()):
            found["no_code"][task] = (
                f"every function in the cells headed '{header}' still raises NotImplementedError"
            )
            continue
        unwritten = [n for n, u in functions.items() if u]
        if [n for n in unwritten if n in elsewhere[task]]:
            found["outside"][task] = [n for n in unwritten if n in elsewhere[task]]
        if [n for n in unwritten if n not in elsewhere[task]]:
            found["unwritten"][task] = [n for n in unwritten if n not in elsewhere[task]]
    for cell in cells:
        source = "".join(cell.get("source", []))
        heading = re.match(r"### (Your answer \([^)]*\))", source)
        if cell.get("cell_type") == "markdown" and heading and "*Your answer:*" in source:
            if not source.split("*Your answer:*", 1)[1].strip():
                found["empty_answers"].append(heading.group(1))
    text = []
    for cell in code_cells:
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                found["errors"].append(f"{out.get('ename')}: {out.get('evalue')}")
            text.append("".join(out.get("text", [])))
    lines = "\n".join(text).splitlines()
    found["missing_reports"] = [
        p for p in REPORT_PREFIXES if not any(p in line for line in lines)
    ]
    found["missing_tests"] = [
        name
        for name in PUBLIC_TESTS
        if not any(line.startswith(f"TEST | {name} |") for line in lines)
    ]
    found["failed_tests"] = [
        line
        for line in lines
        if line.startswith("TEST |") and not line.endswith("| passed")
    ]
    return found


def check_notebook(folder: pathlib.Path, problems: list):
    found = notebook_findings(folder / NOTEBOOK)
    if found["missing"]:
        problems.append(f"{NOTEBOOK} is missing.")
        return
    if found["unreadable"]:
        problems.append(f"{NOTEBOOK} cannot be read as a notebook: {found['unreadable']}")
        return
    for task, why in sorted(found["no_code"].items()):
        problems.append(
            f"{NOTEBOOK}, Task {task}: {why}. Write your Task {task} code in the cells headed "
            f"'# Your code (Task {task})'."
        )
    for task, names in sorted(found["unwritten"].items()):
        raises = "raises" if len(names) == 1 else "raise"
        problems.append(
            f"{NOTEBOOK}, Task {task}: {', '.join(names)} still {raises} NotImplementedError."
        )
    for task, names in sorted(found["outside"].items()):
        problems.append(
            f"{NOTEBOOK}, Task {task}: write {', '.join(names)} in the cells headed "
            f"'# Your code (Task {task})', not in another cell, so that the style check sees "
            f"{'it' if len(names) == 1 else 'them'}."
        )
    if found["not_run"]:
        problems.append(
            f"{NOTEBOOK} has code cells that were not run. Restart and run all, then save."
        )
    elif found["out_of_order"]:
        problems.append(
            f"{NOTEBOOK} was not run in order from the top. Restart and run all, then save."
        )
    for heading in found["empty_answers"]:
        problems.append(f"{NOTEBOOK}: the cell '{heading}' has no answer.")
    for error in found["errors"]:
        problems.append(f"{NOTEBOOK} shows an error: {error}")
    for prefix in found["missing_reports"]:
        problems.append(f"{NOTEBOOK} output has no line starting with '{prefix}'.")
    for name in found["missing_tests"]:
        problems.append(f"{NOTEBOOK} output has no result for the public test {name}.")
    for line in found["failed_tests"]:
        problems.append(f"A public test failed: {line}")


def expect_list(value, length, name, problems):
    if (
        not isinstance(value, list)
        or len(value) != length
        or not all(isinstance(x, (int, float)) for x in value)
    ):
        problems.append(f"{RESULTS_FILE}: {name} must be a list of {length} numbers.")


def epochs_ok(value) -> bool:
    """Early stopping with patience PATIENCE runs at least PATIENCE + 1 epochs, and training runs
    at most MAX_EPOCHS."""
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and PATIENCE + 1 <= value <= MAX_EPOCHS
    )


def check_results(folder: pathlib.Path, problems: list):
    path = folder / RESULTS_FILE
    if not path.exists():
        problems.append(f"{RESULTS_FILE} is missing. Run the whole notebook.")
        return None
    res = json.loads(path.read_text(encoding="utf-8"))
    zid = res.get("zid", "")
    if not (
        isinstance(zid, str) and len(zid) == 8 and zid[0] == "z" and zid[1:].isdigit()
    ):
        problems.append(f"{RESULTS_FILE}: zid must be z followed by seven digits.")
    elif zid == "z0000000" and not ALLOW_PLACEHOLDER:
        problems.append("You have not written your own zID in the first code cell.")
    elif res.get("seed") != zid_to_seed(zid):
        problems.append(
            f"{RESULTS_FILE}: seed does not match your zID. Do not change SEED by hand."
        )
    t1 = res.get("task1", {})
    for key in ("agreement", "inspectors_agreement"):
        if not isinstance(t1.get(key), (int, float)):
            problems.append(f"{RESULTS_FILE}: task1.{key} is missing.")
    if not epochs_ok(t1.get("epochs")):
        problems.append(
            f"{RESULTS_FILE}: task1.epochs must be the number of epochs run, including those "
            f"after the best epoch: a whole number from {PATIENCE + 1} to {MAX_EPOCHS}."
        )
    for robot in ROBOTS:
        rec = res.get("task2", {}).get(robot, {})
        for key in ("success", "steps", "true_return"):
            expect_list(rec.get(key), N_SEEDS, f"task2.{robot}.{key}", problems)
    t3 = res.get("task3", {})
    for key in ("exploit_cells", "uncovered_cells"):
        if not isinstance(t3.get(key), list):
            problems.append(f"{RESULTS_FILE}: task3.{key} is missing.")
    t4 = res.get("task4", {})
    rounds = t4.get("rounds", [])
    if not 1 <= len(rounds) <= MAX_ROUNDS:
        problems.append(
            f"{RESULTS_FILE}: task4.rounds must hold 1 to {MAX_ROUNDS} rounds."
        )
    for index, entry in enumerate(rounds, start=1):
        entry = entry if isinstance(entry, dict) else {}
        if entry.get("round") != index:
            problems.append(
                f"{RESULTS_FILE}: the rounds of task4 must be numbered 1, 2, ..."
            )
        n = entry.get("queries")
        if not isinstance(n, int) or not 0 <= n <= QUERIES_PER_ROUND:
            problems.append(
                f"{RESULTS_FILE}: each round asks 0 to {QUERIES_PER_ROUND} queries."
            )
        if not epochs_ok(entry.get("epochs")):
            problems.append(
                f"{RESULTS_FILE}: each round needs the epochs its retraining ran, a whole "
                f"number from {PATIENCE + 1} to {MAX_EPOCHS}."
            )
    for label in ("before", "after"):
        for key in ("exploit_use", "success", "true_return"):
            expect_list(
                t4.get(label, {}).get(key), N_SEEDS, f"task4.{label}.{key}", problems
            )
    return res


def check_artefacts(folder: pathlib.Path, problems: list, res):
    path = folder / ARTEFACTS_FILE
    if not path.exists():
        problems.append(f"{ARTEFACTS_FILE} is missing. Run the whole notebook.")
        return
    arr = np.load(path)
    rounds = len(res.get("task4", {}).get("rounds", [])) if res else 0
    n = len(arr["query_labels"]) if "query_labels" in arr.files else 0
    shapes = {
        "cost_before": (N_STATES,),
        "cost_after": (N_STATES,),
        "q_learned": (N_SEEDS, N_STATES, 4),
        "q_true": (N_SEEDS, N_STATES, 4),
        "q_time_only": (N_SEEDS, N_STATES, 4),
        "q_after": (N_SEEDS, N_STATES, 4),
        "q_rounds": (rounds, N_STATES, 4),
        "cost_rounds": (rounds, N_STATES),
        "q_rounds_after": (rounds, N_STATES, 4),
        "query_a": (n, MAX_STEPS + 1),
        "query_b": (n, MAX_STEPS + 1),
        "query_labels": (n,),
        "query_round": (n,),
    }
    for key, shape in shapes.items():
        if key not in arr.files:
            problems.append(f"{ARTEFACTS_FILE}: {key} is missing.")
        elif arr[key].shape != shape:
            problems.append(
                f"{ARTEFACTS_FILE}: {key} has shape {arr[key].shape}, expected {shape} "
                f"({rounds} round(s) of the fix, {n} queries)."
            )
        elif not np.issubdtype(arr[key].dtype, np.number) or not np.all(
            np.isfinite(arr[key])
        ):
            problems.append(
                f"{ARTEFACTS_FILE}: {key} holds values that are not numbers."
            )
        elif key.startswith("cost") and np.any(arr[key] < 0):
            problems.append(f"{ARTEFACTS_FILE}: {key} holds negative learned costs.")
    if n > QUERY_BUDGET:
        problems.append(
            f"{ARTEFACTS_FILE}: {n} queries, more than the budget of {QUERY_BUDGET}."
        )
    if "query_round" in arr.files and res:
        counts = [int(np.sum(arr["query_round"] == r)) for r in range(1, rounds + 1)]
        reported = [
            e.get("queries") if isinstance(e, dict) else None
            for e in res.get("task4", {}).get("rounds", [])
        ]
        if sum(counts) != n or counts != reported:
            problems.append(
                f"{ARTEFACTS_FILE}: the queries per round, {counts}, do not match the reported "
                f"counts {reported}."
            )
    if "query_labels" in arr.files and not np.isin(arr["query_labels"], (0, 1)).all():
        problems.append(f"{ARTEFACTS_FILE}: every query answer must be 0 or 1.")


def student_cells(nb: dict) -> list:
    """(task number, cell source) for every code cell headed "# Your code (Task N)", found by
    task_of."""
    cells = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        task = task_of(source)
        if task is not None:
            cells.append((task, source))
    return cells


def style_findings(notebook: pathlib.Path) -> dict:
    """The style check of the specification: pycodestyle on each cell headed "Your code", with
    STYLE_MAX_LINE and STYLE_IGNORE. Returns {task number: [finding, ...]} for tasks with findings.
    Both checkers call this function, so they always agree."""
    import pycodestyle

    class Report(pycodestyle.BaseReport):
        """Collects the findings instead of printing them."""

        def __init__(self, options):
            super().__init__(options)
            self.found = []

        def error(self, line_number, offset, text, check):
            code = super().error(line_number, offset, text, check)
            if code:
                self.found.append(f"line {line_number}: {text}")
            return code

    nb = json.loads(notebook.read_text(encoding="utf-8"))
    guide = pycodestyle.StyleGuide(
        max_line_length=STYLE_MAX_LINE, ignore=list(STYLE_IGNORE), quiet=True
    )
    found: dict = {}
    for task, source in student_cells(nb):
        report = Report(guide.options)
        lines = (source.rstrip("\n") + "\n").splitlines(keepends=True)
        pycodestyle.Checker(
            lines=lines, options=guide.options, report=report
        ).check_all()
        found.setdefault(task, []).extend(
            f"Task {task} cell, {f}" for f in report.found
        )
    return {task: items for task, items in found.items() if items}


def check_style(folder: pathlib.Path, problems: list):
    path = folder / NOTEBOOK
    if not path.exists():
        return
    try:
        found = style_findings(path)
    except ImportError:
        problems.append(
            "The style check needs pycodestyle: install the packages in requirements.txt."
        )
        return
    for task, items in sorted(found.items()):
        shown = "\n    ".join(items[:10])
        more = f"\n    ... and {len(items) - 10} more" if len(items) > 10 else ""
        problems.append(
            f"Style check: your Task {task} code has {len(items)} finding(s). Until every "
            f"code cell passes, you lose 1 mark:\n    {shown}{more}"
        )


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = pathlib.Path(args[0]) if args else pathlib.Path(".")
    problems: list = []
    check_notebook(folder, problems)
    res = check_results(folder, problems)
    check_artefacts(folder, problems, res)
    check_style(folder, problems)
    if problems:
        print("Format problems found:")
        for p in problems:
            print(f"- {p}")
        sys.exit(1)
    print("Format OK: a2.ipynb, results.json and artefacts.npz are ready to submit.")


if __name__ == "__main__":
    main()
