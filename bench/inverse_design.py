"""Predeclared factor settings for the paired RWKV search diagnostic."""

from itertools import combinations

START = {"text": 160, "records": 96}
STOP = {"text": 192, "records": 128}
LENGTH = {"text": 512, "records": 589}
FACTORS = ("transfer", "iteration", "pivot")
# Move slots, request three iterations, choose both diagonal pivots.
CELLS = {
    "fixed": (0, 0, 0),
    "calibrated": (1, 0, 0),
    "fixed3": (0, 1, 0),
    "refined": (1, 1, 0),
    "pivot_fixed": (0, 0, 1),
    "pivot": (1, 0, 1),
    "pivot_fixed3": (0, 1, 1),
    "pivot3": (1, 1, 1),
}
ORIGINAL = ("fixed", "calibrated")
METHODS = ("dense", "inverse", *(m for m in CELLS if m not in ORIGINAL))
PAIRS = (
    ("calibrated", "fixed", 0.02),
    ("refined", "fixed3", 0.02),
    ("pivot", "pivot_fixed", 0.02),
    ("pivot3", "pivot_fixed3", 0.02),
    ("calibrated", "inverse", 0.05),
    ("refined", "inverse", 0.05),
    ("pivot", "inverse", 0.05),
    ("pivot3", "inverse", 0.05),
    ("refined", "calibrated", 0.0),
    ("pivot", "calibrated", 0.0),
    ("pivot3", "refined", 0.0),
    ("pivot3", "pivot", 0.0),
)
EFFECTS = tuple(c for k in (1, 2, 3) for c in combinations(FACTORS, k))
DRAWS = 1600000


def depth(name):
    return 3 if name == "inverse" or CELLS[name][1] else 1


def fixed(name):
    return name == "inverse" or not CELLS[name][0]
