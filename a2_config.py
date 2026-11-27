"""Every fixed value in COMP9414 Assignment 2 (T3 2026), in one place.

The specification, rubric, tutor guide, starter code and both checkers take their values from
this file, so do not edit it.
"""

# --- Floor and rules -------------------------------------------------------------------------
GRID = 10  # the floor is GRID x GRID cells, cell s = GRID * row + column
START = 0  # cell (0, 0), the loading bay
GOAL = 99  # cell (9, 9), the assembly line
ACTION_NAMES = ("left", "down", "right", "up")  # actions 0, 1, 2, 3
P_INTENDED = 0.9  # probability that the robot moves in the chosen direction
P_SLIP = 0.05  # probability of each of the two sideways moves
MAX_STEPS = 100  # an episode is truncated after this many steps
STEP_COST = 1.0  # every step costs 1 (task reward -1 per step)
GOAL_REWARD = 20.0  # reward for reaching the goal (the episode then terminates)
GAP_COLUMNS = (6, 7, 8)  # possible columns of the gap in the shelf block
FEATURE_NAMES = ("wetness", "traffic", "lighting", "clutter")

# --- Inspectors and data ---------------------------------------------------------------------
BETA = 1.0  # inspectors' consistency: P(A preferred) = sigmoid(BETA * (R*(A) - R*(B)))
N_TRAIN_PAIRS = 300  # logged training pairs
N_TEST_PAIRS = 200  # test pairs
QUERIES_PER_ROUND = 30  # queries per round of the fix (Task 4)
MAX_ROUNDS = 2  # rounds of the fix
QUERY_BUDGET = QUERIES_PER_ROUND * MAX_ROUNDS  # queries allowed in total

# --- Reward model (Task 1) ---------------------------------------------------------------------
TRAIN_LR = 0.01  # Adam learning rate
BATCH_SIZE = 32
MAX_EPOCHS = 300
PATIENCE = 20  # early stopping on validation loss, restoring the best weights
VAL_SPLIT = 0.2  # share of shuffled training pairs held out for validation
MODEL_SEED = 0  # random seed for the reward model

# --- Robot (Task 2) ----------------------------------------------------------------------------
ALPHA = 0.1  # Q-learning step size
GAMMA = 0.99  # discount factor
EPS_START = 1.0  # epsilon at the first episode
EPS_DECAY = 0.995  # epsilon is multiplied by this after every episode ...
EPS_MIN = 0.01  # ... down to this floor
EPISODES = 3000  # training episodes per robot
ROBOT_SEEDS = (0, 1, 2, 3, 4)  # five training seeds per robot
EVAL_EPISODES = 200  # greedy evaluation episodes
EVAL_SEED = 1000  # the evaluation environment is created with this seed

# --- Exploit and fix (Tasks 3 and 4) ---------------------------------------------------------
EXPLOIT_VISIT = (
    0.5  # an exploit cell is entered in at least this share of evaluation episodes ...
)
EXPLOIT_GAP = 2.0  # ... and its true hazard exceeds its learned cost by more than this
USE_VISIT = (
    0.2  # an uncovered cell is "used" if entered in more than this share of episodes
)
FIX_LR = 0.003  # learning rate for warm-start retraining in the fix
FIX_CLIPNORM = (
    1.0  # Adam's clipnorm (each gradient's norm, not global_clipnorm) in the fix
)
ALT_NOISE = (
    0.5  # alternative routes add uniform noise in [0, ALT_NOISE] to each cell's cost
)
QUERY_SEED = 2000  # seed for the rollouts and noise used to build queries
ROLLOUT_TRIES = (
    10  # a query rolls the robot out until it reaches the goal, at most this often
)
FIXED_EXPLOIT_USE = (
    0.1  # the fix counts as working if exploit cells are entered in at most 10% ...
)
FIXED_SUCCESS = (
    0.95  # ... of episodes and the robot still reaches the goal in at least 95%
)

# --- Live discussion changes -------------------------------------------------------------------
LIVE_EPOCH_CAP = (
    50  # live reward-model changes train from scratch for at most this many epochs
)

# --- Marks -------------------------------------------------------------------------------------
TASK_MARKS = {"task1": 2, "task2": 2, "task3": 2, "task4": 2}
TOPIC_MARKS = {"topic1": 4, "topic2": 4, "topic3": 4}
# Each discussion question scores 2, 1 or 0, and a topic's three scores (0 to 6) give its mark.
POINTS_TO_MARK = {6: 4, 5: 3, 4: 2, 3: 2, 2: 1, 1: 1, 0: 0}
TOTAL_MARKS = sum(TASK_MARKS.values()) + sum(TOPIC_MARKS.values())  # 20
GATE = {"task1": "topic1", "task2": "topic2", "task3": "topic3", "task4": "topic3"}
GATE_MIN_TOPIC = 2  # a task's marks count only if its topic scores at least this
AGREEMENT_TOLERANCE = 0.05  # Task 1's minimum agreement is the inspectors' own minus this
# Learned costs whose sd over the open cells is below CONSTANT_SPREAD are nearly constant and fail
# the Task 1 check. After a round of the fix, an sd below COLLAPSE_SPREAD sets off the collapse
# warning.
CONSTANT_SPREAD = 0.005
COLLAPSE_SPREAD = 0.01
TRUE_ROBOT_SUCCESS = (
    0.95  # Task 2 minimum standard: the reference robot succeeds in at least this share
)
LATE_PER_DAY = 1  # marks deducted per day or part day late (5% of 20)
LATE_MAX_DAYS = 5  # after this many days a submission gets zero

# --- Dates (Sydney time) -----------------------------------------------------------------------
DATE_OPEN = "Fri 23/10/2026 18:00"
DATE_DUE = "Fri 13/11/2026 18:00"
DATE_CUTOFF = "Wed 18/11/2026 18:00"
DISCUSSION_WEEK = "Week 10 (Mon 16/11/2026 to Fri 20/11/2026)"
SLOT_MINUTES = 15

# --- Files -------------------------------------------------------------------------------------
NOTEBOOK = "a2.ipynb"
RESULTS_FILE = "results.json"
ARTEFACTS_FILE = "artefacts.npz"
TERM_ID = 20263  # salt for every random stream, so floors differ from other terms
PUBLIC_TESTS = (
    "route_counts",
    "worked_example",
    "q_update",
)  # the notebook's public tests

# --- Code style --------------------------------------------------------------------------------
# Both checkers run pycodestyle (the PEP 8 checker) on the cells headed "Your code", with these
# settings. The ignored codes are pycodestyle's defaults plus E203, because PEP 8 allows spaces
# around the colon of a slice.
STYLE_MAX_LINE = 99  # longest line allowed (PEP 8 allows up to 99)
STYLE_IGNORE = ("E121", "E123", "E126", "E203", "E226", "E24", "E704", "W503", "W504")
STYLE_RULE = (
    "Your code cells must also pass the style check that check_submission.py runs: pycodestyle, "
    f"the PEP 8 checker, with lines of up to {STYLE_MAX_LINE} characters and the settings in "
    "a2_config.py. If any code cell fails it, you lose 1 mark, whether the check finds one "
    "problem or many. That mark comes off your implementation marks only, never your discussion "
    "marks. So if the discussion requirement has already left you no implementation marks, you "
    "lose nothing more for style."
)

# --- Settings used everywhere from here (each is one edit) -------------------------------------
# The tested Python and package versions live in requirements.txt. An Intel Mac cannot install
# the TensorFlow version listed there, so with Python 3.12 it installs INTEL_MAC_SET instead, as
# the specification shows.
INTEL_MAC_SET = (
    "tensorflow==2.16.2",
    "keras==3.15.1",
    "numpy==1.26.4",
    "matplotlib==3.11.2",
    "nbformat==5.11.1",
    "ipykernel==7.4.0",
    "pycodestyle==2.15.0",
)
