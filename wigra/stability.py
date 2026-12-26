"""Exact optimality and sensitivity of a fixed-occupancy allocation."""

import math
from bisect import insort
from fractions import Fraction
from itertools import product
from operator import index
from typing import NamedTuple


class Certificate(NamedTuple):
    margin: Fraction
    exchange: tuple[tuple[int, int], ...]


def certify(costs, removals):
    """Certify a table with one to three costs per head and fixed total removals.

    Costs are interpreted as binary64, with +infinity for unavailable actions.
    A negative margin identifies a better allocation. Otherwise the margin is
    the largest r in [0, 1] preserving optimality when every row is multiplied
    independently by any number in [1-r, 1+r]. The exchange lists new removal
    counts for the heads attaining a margin below one. Ties count as optimal.
    """
    candidates = {d: [] for d in (-2, -1, 1, 2)}
    for h, (row, action) in enumerate(zip(costs, removals, strict=True)):
        a = index(action)
        values = tuple(map(float, row))
        if not 0 <= a < len(values) <= 3 or not math.isfinite(values[a]):
            raise ValueError("invalid menu or selected removal count")
        current = Fraction(values[a])
        for b, value in enumerate(values):
            if a == b or value == math.inf:
                continue
            if not math.isfinite(value):
                raise ValueError("expected a finite cost or positive infinity")
            best = candidates[b - a]
            insort(best, (Fraction(value) - current, h, b))
            del best[3:]

    result = Certificate(Fraction(1), ())
    for steps in ((1, -1), (2, -2), (2, -1, -1), (-2, 1, 1)):
        for moves in product(*(candidates[d] for d in steps)):
            if len({h for _, h, _ in moves}) != len(steps):
                continue
            distance = sum(abs(delta) for delta, _, _ in moves)
            if distance:
                ratio = sum(delta for delta, _, _ in moves) / distance
                if ratio < result.margin:
                    result = Certificate(ratio, tuple((h, b) for _, h, b in moves))
    return result
