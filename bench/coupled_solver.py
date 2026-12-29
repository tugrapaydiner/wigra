"""Integer certificates for one layer with interactions between head outputs."""

from heapq import heappop, heappush
from math import frexp, isqrt, ldexp
from typing import NamedTuple

import numpy as np

MAX_HEADS = 32
WIDTH = 40
FACTOR = 64
EXPANSIONS = 4096


class Bound(NamedTuple):
    anchor: tuple
    feasible: tuple
    shift: int
    lower: int
    upper: int
    expanded: int
    evaluated: int


def lattice(vectors):
    """Encode the quadratic objective, with the zero-cut sum in column zero."""
    a = np.asarray(vectors, dtype=np.float64)
    if (
        a.ndim != 3
        or not 1 <= len(a) <= MAX_HEADS
        or a.shape[1] != 3
        or a.shape[2] == 0
    ):
        raise ValueError("expected three vector slots for each head")
    z = np.vstack((a[:, 0].sum(0), (a[:, 1:] - a[:, :1]).reshape(2 * len(a), -1)))
    gram = z @ z.T
    if not np.isfinite(gram).all():
        raise ValueError("nonfinite projection")
    peak = np.max(np.abs(gram))
    exponent = frexp(peak)[1] - WIDTH if peak else 0
    unit = ldexp(1.0, exponent)
    if not unit:
        raise ValueError("unrepresentable grid")
    rounded = np.rint(gram / unit).astype(np.int64)
    if not np.array_equal(rounded, rounded.T):
        raise ArithmeticError("asymmetric Gram matrix")
    return rounded, unit


def _menu(prices, free, caps, total):
    """Exact linear-price completion, with arbitrary two-cut discounts."""
    entries = []
    plan = {}
    for i in free:
        plan[i] = 0
        if caps[i] == 0:
            continue
        v = prices[i]
        a = int(v[1]) - int(v[0])
        if caps[i] == 2:
            b = int(v[2]) - int(v[0])
            if b < 2 * a:
                entries.extend(((b, True, i, 2), (b, True, i, 3)))
                continue
            entries.append((2 * (b - a), False, i, 1))
        entries.append((2 * a, False, i, 0))
    if not 0 <= total <= len(entries):
        raise ValueError("unreachable total")
    entries.sort()
    for _, _, i, _ in entries[:total]:
        plan[i] += 1
    if total < len(entries) and entries[total][-1] == 3:
        split = entries[total][2]
        plan[split] -= 1
        # Fill the last slot directly or take the boundary pair and
        # undo a single increment within the selected prefix.
        both = int(prices[split][2]) - int(prices[split][0])
        best = None
        for i, k in plan.items():
            if k < caps[i]:
                add = (int(prices[i][k + 1]) - int(prices[i][k]), i, False)
                best = add if best is None else min(best, add)
            if k:
                undo = (both + int(prices[i][k - 1]) - int(prices[i][k]), i, True)
                best = undo if best is None else min(best, undo)
        _, head, give = best
        if give:
            plan[split] += 2
            plan[head] -= 1
        else:
            plan[head] += 1
    return sum(int(prices[j][k]) for j, k in plan.items()), plan


def additive(prices, caps, total):
    _, plan = _menu(prices, range(len(caps)), caps, total)
    return tuple(plan.values())


def _factor(matrix, heads, shift):
    """Rounded triangular factor. Only its integer entries enter the proof."""
    target = FACTOR * matrix
    target -= shift * matrix * (heads[:, None] == heads)
    out = np.zeros_like(matrix)
    budget = np.full(len(matrix), 1 << 48, dtype=np.int64)
    for i in range(len(out)):
        pivot = int(target[i, i])
        if pivot <= 0:
            continue
        root = isqrt(pivot)
        if pivot - root * root > root:
            root += 1
        row = (target[i, i:] + root // 2) // root
        if np.any(np.abs(row) > 1 << 24) or np.any(row * row > budget[i:]):
            continue
        budget[i:] -= row * row
        out[i, i:] = row
        target[i:, i:] -= row[:, None] * row
    return out


class Coupled:
    """Represent one action per head, with a prescribed total number of cuts."""

    def __init__(self, gram, limits, total):
        h = len(limits)
        gram = np.asarray(gram)
        if (
            not 1 <= h <= MAX_HEADS
            or gram.shape != (2 * h + 1, 2 * h + 1)
            or gram.dtype.kind != "i"
            or np.any(gram < -(1 << WIDTH))
            or np.any(gram > (1 << WIDTH))
            or not np.array_equal(gram.T, gram)
        ):
            raise ValueError("invalid integer Gram table")
        if (
            not all(type(k) is int and 0 <= k <= 2 for k in limits)
            or type(total) is not int
            or not 0 <= total <= sum(limits)
        ):
            raise ValueError("invalid removal limits")
        self.caps = tuple(limits)
        self.total = total
        self.g = np.pad(gram.astype(np.int64), ((0, 1), (0, 1)))
        self.index = np.column_stack(
            (np.full(h, 2 * h + 1), np.arange(1, 2 * h + 1).reshape(h, 2))
        )
        self.rows = np.arange(h)

    def _indices(self, plan):
        if (
            len(plan) != len(self.caps)
            or sum(plan) != self.total
            or not all(
                type(k) is int and 0 <= k <= v
                for k, v in zip(plan, self.caps, strict=True)
            )
        ):
            raise ValueError("infeasible plan")
        return self.index[self.rows, plan]

    def score(self, plan):
        at = np.r_[0, self._indices(plan)]
        return int(self.g[np.ix_(at, at)].sum())

    def _exchange(self, plan):
        """Best legal one- or two-unit exchange between any two heads."""
        old = self._indices(plan)
        g = self.g
        grad = g[:, np.r_[0, old]].sum(1)
        h = np.array(plan)
        result = plan
        lowest = 0
        for d in (1, 2):
            plus = np.flatnonzero(h + d <= self.caps)
            minus = np.flatnonzero(h >= d)
            if not len(plus) or not len(minus):
                continue
            a = self.index[plus, h[plus] + d]
            b = self.index[minus, h[minus] - d]
            u, v = old[plus], old[minus]

            def delta(x, y):
                return 2 * (grad[x] - grad[y] - g[x, y]) + g[x, x] + g[y, y]

            cross = (
                g[a[:, None], b]
                - g[a[:, None], v]
                - g[u[:, None], b]
                + g[u[:, None], v]
            )
            cost = delta(a, u)[:, None] + delta(b, v) + 2 * cross
            cost[plus[:, None] == minus] = 0
            i, j = np.unravel_index(cost.argmin(), cost.shape)
            if cost[i, j] < lowest:
                lowest = int(cost[i, j])
                nxt = list(plan)
                nxt[plus[i]] += d
                nxt[minus[j]] -= d
                result = tuple(nxt)
        return result

    def local(self):
        """Supply a feasible upper bound independently of the later search."""
        g = self.g
        plan = additive((2 * g[0] + g.diagonal())[self.index], self.caps, self.total)
        for _ in range(2 * len(plan)):
            other = self._exchange(plan)
            if other == plan:
                return plan
            if self.score(other) >= self.score(plan):
                raise ArithmeticError("exchange did not improve")
            plan = other
        return plan

    def _differences(self, anchor):
        """Cost differences when replacing the action at one or two heads."""
        heads = len(self.caps)
        g = self.g
        idx = self._indices(anchor)
        a = self.index.ravel()
        b = idx.repeat(3)
        grad = g[:, np.r_[0, idx]].sum(1)
        gram = g[a[:, None], a] - g[a[:, None], b] - g[b[:, None], a] + g[b[:, None], b]
        linear = 2 * (grad[a] - grad[b]) + gram.diagonal()
        return (FACTOR * linear).reshape(heads, 3), gram

    def _prices(self, anchor, forbidden=None):
        """Choose a factor by its certified lower bound before branching."""
        n = len(self.caps)
        linear, gram = self._differences(anchor)
        if forbidden is None:
            forbidden = np.zeros((n, 3), bool)
        h, k = np.nonzero(
            ~forbidden
            & (np.arange(3) <= np.array(self.caps)[:, None])
            & (np.arange(3) != np.array(anchor)[:, None])
        )
        ids = h * 3 + k
        part = gram[np.ix_(ids, ids)]
        best = None
        for shift in range(FACTOR, -1, -8):
            r = _factor(part, h, shift)
            squares = r.T @ r
            rem = FACTOR * part - squares
            rem[h[:, None] == h] = 0
            rows = np.zeros((n, 3, n, 3), dtype=np.int64)
            rows[h[:, None], k[:, None], h, k] = rem
            penalties = rows.min(3)
            prices = linear + penalties.sum(2)
            prices[h, k] -= squares.diagonal()
            prices[forbidden] = 1 << 61
            bound, _ = _menu(prices, range(n), self.caps, self.total)
            if best is None or bound > best:
                best = bound
                pick = shift, prices, penalties.transpose(2, 0, 1)
            if best == 0:
                break
        return linear, (2 * FACTOR * gram).reshape(n, 3, n, 3), *pick

    def _prune(self, anchor):
        """Delete changes whose forced completion cannot improve the anchor."""
        n = len(self.caps)
        exclude = np.zeros((n, 3), bool)
        best = None
        for _ in range(6):
            state = self._prices(anchor, exclude)
            prices = state[3]
            root = _menu(prices, range(n), self.caps, self.total)[0]
            if best is None or root > best:
                pick = state, exclude.copy()
                best = root
            if best == 0:
                break
            prev = int(exclude.sum())
            for i, m in enumerate(self.caps):
                free = [j for j in range(n) if j != i]
                capacity = sum(self.caps) - m
                for k in range(m + 1):
                    if k == anchor[i] or exclude[i, k]:
                        continue
                    if (
                        not 0 <= self.total - k <= capacity
                        or int(prices[i, k])
                        + _menu(prices, free, self.caps, self.total - k)[0]
                        >= 0
                    ):
                        exclude[i, k] = True
            if int(exclude.sum()) == prev:
                break
        return pick

    def bound(self, max_nodes=EXPANSIONS):
        """Two-sided certificate at any node budget, in 1/64 grid units."""
        if type(max_nodes) is not int or max_nodes < 0:
            raise ValueError("invalid search limit")
        anchor = feasible = self.local()
        (linear, pairs, shift, price, discount), disabled = self._prune(anchor)
        n = len(anchor)
        upper = FACTOR * self.score(anchor)
        heap = []
        expanded = evaluated = 0

        def visit(free, fixed, remaining, cost, actual, prices, parent):
            nonlocal upper, feasible, evaluated
            add, plan = _menu(prices, free, self.caps, remaining)
            lower = cost + add
            if parent is not None:
                lower = max(parent, lower)
            if lower >= upper:
                return
            choices = dict(fixed)
            choices.update(plan)
            complete = tuple(choices[i] for i in range(n))
            score = FACTOR * self.score(complete)
            evaluated += 1
            if score < lower:
                raise ArithmeticError("inconsistent certificate")
            if score < upper:
                upper, feasible = score, complete
            if lower >= upper:
                return
            # Pin the change that received the largest optimistic discount.
            _, head = max(
                (int(actual[i, k] - prices[i, k]), i)
                for i, k in plan.items()
                if anchor[i] != k
            )
            heappush(
                heap,
                (lower, evaluated, head, free, fixed, remaining, cost, actual, prices),
            )

        visit(tuple(range(n)), (), self.total, upper, linear, price, None)
        while heap and heap[0][0] < upper and expanded < max_nodes:
            parent, _, i, free, fixed, remaining, cost, actual, prices = heappop(heap)
            expanded += 1
            free = tuple(a for a in free if a != i)
            least = max(0, remaining - sum(self.caps[a] for a in free))
            for k in range(least, min(self.caps[i], remaining) + 1):
                # Interactions with this head now have known coefficients.
                if disabled[i, k]:
                    continue
                change = pairs[i, k]
                visit(
                    free,
                    fixed + ((i, k),),
                    remaining - k,
                    cost + int(actual[i, k]),
                    actual + change,
                    prices + change - discount[i],
                    parent,
                )
        lower = min(upper, heap[0][0]) if heap else upper
        return Bound(anchor, feasible, shift, lower, upper, expanded, evaluated)
