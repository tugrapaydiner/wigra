"""Minimax additive field prices for finite memory plans and unseen reads.

A common field surcharge is added both to the predicted price and the true
loss. For each possible read the sharp worst-case regret is the range of
the residual. A small LP proposes the prices and a signed pair of mixtures.
Only integer arithmetic on the supplied binary64 data certifies the gap.
"""

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

import numpy as np

SCALE = 1 << 42
TOLERANCE = Fraction(1, 20_000_000)


@dataclass(frozen=True)
class Certificate:
    """Prices in range/SCALE units and (read, feasible action, signed mass)."""

    prices: tuple
    witness: tuple


@dataclass(frozen=True)
class Bounds:
    lower: Fraction
    upper: Fraction
    spread: Fraction


def _integer(v):
    return isinstance(v, Integral) and not isinstance(v, (bool, np.bool_))


def _exact(x):
    """Common denominator of the exact binary64 values, a power of two."""
    terms = [float(v).as_integer_ratio() for v in x.flat]
    den = max(q for _, q in terms)
    return np.array([p * (den // q) for p, q in terms], dtype=object).reshape(
        x.shape
    ), den


class Library:
    """Feasible plans for a table of field costs in integer bit planes.

    planes[source, key_or_value, label] gives the cost. Every label must
    be reachable within the joint capacity. Rows of actions are feasible
    plans in lexicographic order. Each adjacent pair of columns selects
    the key label and the value label at one source.
    """

    def __init__(self, planes, capacity):
        b = np.asarray(planes)
        if (
            b.ndim != 3
            or b.shape[1] != 2
            or b.shape[0] < 1
            or b.shape[-1] < 2
            or b.dtype.kind not in "iu"
            or not _integer(capacity)
            or not 0 <= capacity <= 2**48
            or np.any(b < 0)
            or np.any(b > 2**48)
        ):
            raise ValueError("expected nonnegative integer plane counts and capacity")
        self.s, _, self.m = b.shape
        d = 2 * self.s
        if d > 16 or self.m**d * d * self.m > 4_000_000:
            raise ValueError("library exceeds the enumeration limit")
        prices = b.reshape(d, self.m).astype(np.int64)
        base = prices.argmin(1)
        candidates = np.indices((self.m,) * d, dtype=np.int32).reshape(d, -1).T
        cost = prices[np.arange(d), candidates].sum(1)
        self.actions = candidates[cost <= capacity]
        if not len(self.actions):
            raise ValueError("no feasible plan")
        # One column per nonreference label. Flipping any reachable label in
        # the cheapest plan must be feasible under this single additive cap.
        columns = [(j, i) for j in range(d) for i in range(self.m) if i != base[j]]
        z = np.column_stack([self.actions[:, j] == i for j, i in columns])
        weight = z.sum(axis=1)
        self.base = int(np.flatnonzero(weight == 0)[0])
        single = np.flatnonzero(weight == 1)
        if len(single) != len(columns):
            raise ValueError("remove labels unreachable under the plane cap")
        self.flips = single[np.argsort(z[single].argmax(1))]
        self.features = z.astype(np.int8)
        self.fields = tuple(columns)
        for array in (self.actions, self.flips, self.features):
            array.setflags(write=False)

    def totals(self, losses):
        """Accumulate losses[read, source, key_label, value_label] exactly.

        Return an integer array [read, feasible_plan] and a common divisor.
        Each summand is a finite, nonnegative float with at most 64 bits.
        """
        x = np.asarray(losses)
        if (
            x.ndim != 4
            or x.shape[1:] != (self.s, self.m, self.m)
            or not 1 <= len(x) <= 32
            or len(x) * len(self.actions) > 600_000
            or x.dtype.kind != "f"
            or x.dtype.itemsize > 8
            or not np.isfinite(x).all()
            or np.any(x < 0)
        ):
            raise ValueError("invalid read by source loss table")
        values, den = _exact(x)
        scores = np.zeros((len(x), len(self.actions)), dtype=object)
        for j in range(self.s):
            k, v = self.actions[:, 2 * j : 2 * j + 2].T
            scores += values[:, j, k, v]
        return scores, den

    def _repair(self, active, weights, count):
        """Enforce both common read masses and common field marginals exactly."""
        n, d = self.features.shape
        signs = {}
        read = [0] * count
        marginal = [0] * d

        def add(u, a, w):
            key = int(u), int(a)
            signs[key] = signs.get(key, 0) + int(w)

        for index, value in zip(active, weights, strict=True):
            w = round(float(value) * SCALE)
            if w:
                u, a = divmod(int(index), n)
                add(u, a, w)
                read[u] += w
                for j in np.flatnonzero(self.features[a]):
                    marginal[j] += w
        for u, w in enumerate(read):
            add(u, self.base, -w)
        for j, w in enumerate(marginal):
            add(0, self.flips[j], -w)
            add(0, self.base, w)
        return tuple((u, a, w) for (u, a), w in sorted(signs.items()) if w)

    def _verify(self, scores, den, cert):
        m, n = scores.shape
        d = self.features.shape[1]
        if len(cert.prices) != d or not all(
            _integer(x) and abs(int(x)) <= 4 * SCALE for x in cert.prices
        ):
            raise ValueError("invalid additive price vector")
        combined = self.features @ np.array(cert.prices, dtype=np.int64)
        span = max(max(x) - min(x) for x in scores)
        residual = scores * SCALE - combined.astype(object) * span
        radius = max(max(x) - min(x) for x in residual)
        signed, mass = 0, 0
        read = [0] * m
        marginal = [0] * d
        seen = set()
        for u, a, w in cert.witness:
            if (
                not all(map(_integer, (u, a, w)))
                or not (0 <= u < m and 0 <= a < n and 0 < abs(int(w)) <= 4 * SCALE)
                or (u, a) in seen
            ):
                raise ValueError("invalid signed measure")
            seen.add((u, a))
            w = int(w)
            mass += max(w, 0)
            signed += w * scores[u, a]
            read[u] += w
            for j in np.flatnonzero(self.features[a]):
                marginal[j] += w
        if any(read) or any(marginal):
            raise ValueError("unequal read or field marginals")
        lower = Fraction(abs(signed), den * max(1, mass))
        upper = Fraction(radius, den * SCALE)
        spread = Fraction(span, den)
        if not 0 <= upper - lower <= TOLERANCE * spread:
            raise ValueError("uncertified minimax gap")
        return Bounds(lower, upper, spread)

    def verify(self, losses, cert):
        """Recheck a witness without optimizing or importing a numerical solver."""
        return self._verify(*self.totals(losses), cert)

    def solve(self, losses):
        """Use constraint generation for a small LP with a row per extremal plan."""
        from scipy.optimize import linprog

        scores, den = self.totals(losses)
        m, n = scores.shape
        low = scores.min(1, keepdims=True)
        span = max((scores.max(1) - low.ravel()).tolist())
        d = self.features.shape[1]
        if not span:
            cert = Certificate((0,) * d, ())
            return cert, self._verify(scores, den, cert)
        # Subtract offsets before conversion to avoid catastrophic cancellation.
        # Rounding here can affect candidate prices, never their verification.
        target = np.asarray((scores - low) / span, dtype=np.float64)
        features = self.features.astype(np.float64)
        current = {
            u * n + int(i)
            for u in range(m)
            for i in (self.base, *self.flips, target[u].argmin(), target[u].argmax())
        }
        objective = np.zeros(d + m + 1)
        objective[-1] = 1
        # For each read u, fit target - features @ price in [b_u, b_u + width].
        while True:
            active = np.array(sorted(current), dtype=np.int64)
            u, a = np.divmod(active, n)
            matrix = np.column_stack((features[a], np.eye(m)[u]))
            zeros = np.zeros(len(active))
            constraints = np.vstack(
                (
                    np.column_stack((-matrix, zeros - 1)),
                    np.column_stack((matrix, zeros)),
                )
            )
            values = target[u, a]
            solution = linprog(
                objective,
                constraints,
                np.r_[-values, values],
                bounds=(None, None),
                method="highs-ds",
                options={
                    "dual_feasibility_tolerance": 1e-9,
                    "primal_feasibility_tolerance": 1e-9,
                },
            )
            if not solution.success:
                raise ArithmeticError("price optimization failed")
            residual = target - features @ solution.x[:d]
            previous = len(current)
            for j, row in enumerate(residual):
                current.update((j * n + int(row.argmin()), j * n + int(row.argmax())))
            if len(current) == previous:
                break
        plus, minus = np.split(-solution.ineqlin.marginals, 2)
        cert = Certificate(
            tuple(round(float(x) * SCALE) for x in solution.x[:d]),
            self._repair(active, plus - minus, m),
        )
        return cert, self._verify(scores, den, cert)

    def _game(self, losses):
        scores, den = self.totals(losses)
        regret = scores - scores.min(1, keepdims=True)
        return regret, den

    def pure(self, losses):
        """Exact worst-case regret of the best single plan, without surcharges."""
        regret, den = self._game(losses)
        return Fraction(min(regret.max(0)), den)

    def joint(self, losses):
        """Sharp residual range for common, unrestricted plan prices.

        Maximize the mean edge weight over all directed cycles of reads.
        The edge from v to u has weight max_a [L(u,a)-L(v,a)]. Removing
        one offset per read does not change any closed walk.
        """
        regret, den = self._game(losses)
        size = len(regret)
        edge = [[max(u - v) for u in regret] for v in regret]
        best = Fraction()
        for start in range(size):
            paths = edge[start].copy()
            for k in range(1, size + 1):
                best = max(best, Fraction(paths[start], den * k))
                paths = [
                    max(x + y for x, y in zip(paths, incoming, strict=True))
                    for incoming in zip(*edge, strict=True)
                ]
        return best

    def ray(self, losses, prices):
        """Fit one nonnegative scale for an existing additive price.

        prices[field, label] uses the same field order as actions. Return
        the exact optimal scale and worst residual range. Each supporting
        line is a same-read difference of two plans. A line with negative
        slope and another with nonnegative slope give a lower bound at
        their intersection. Query the actual envelope there and replace
        the support on the side indicated by its slope.
        """
        x = np.asarray(prices)
        if (
            x.shape != (2 * self.s, self.m)
            or x.dtype.kind != "f"
            or x.dtype.itemsize > 8
            or not np.isfinite(x).all()
        ):
            raise ValueError("invalid field price matrix")
        rates, scale = _exact(x)
        cost = rates[np.arange(len(x)), self.actions].sum(axis=1)
        scores, den = self.totals(losses)

        def support(a, b):
            delta = scores * b - cost * a
            lo, hi = delta.argmin(1), delta.argmax(1)
            i = np.arange(len(delta))
            j = int((delta[i, hi] - delta[i, lo]).argmax())
            p, q = hi[j], lo[j]
            return scores[j, p] - scores[j, q], cost[q] - cost[p]

        low, left = support(0, 1)
        if left >= 0:
            return Fraction(), Fraction(low, den)
        high, right = 0, 0
        while True:
            a, b = low - high, right - left
            value, slope = support(a, b)
            width = value * b + slope * a
            if width == low * b + left * a:
                return Fraction(a * scale, b * den), Fraction(width, b * den)
            if slope < 0:
                low, left = value, slope
            else:
                high, right = value, slope

    def randomized(self, losses):
        """Best hidden-read mixture when nature cannot see the sampled plan."""
        from scipy.optimize import linprog

        regret, den = self._game(losses)
        span = regret.max()
        if span:
            m, n = regret.shape
            # Maximize t with a probability q on reads such that Rᵀq >= t.
            constraints = np.column_stack(
                (-np.asarray(regret.T / span, float), np.ones(n))
            )
            result = linprog(
                np.r_[np.zeros(m), -1.0],
                constraints,
                np.zeros(n),
                np.r_[np.ones(m), 0.0][None, :],
                [1.0],
                bounds=[(0, None)] * m + [(None, None)],
                method="highs-ds",
                options={
                    "dual_feasibility_tolerance": 1e-9,
                    "primal_feasibility_tolerance": 1e-9,
                },
            )
            if not result.success:
                raise ArithmeticError("mixture optimization failed")

            def frequencies(x):
                weights = np.rint(x * SCALE).astype(np.int64)
                return tuple(
                    (int(i), int(weights[i])) for i in np.flatnonzero(weights > 0)
                )

            cert = Mixture(
                frequencies(result.x[:-1]), frequencies(-result.ineqlin.marginals)
            )
        else:
            cert = Mixture(((0, 1),), ((0, 1),))
        return cert, _check_game(regret, den, cert)

    def verify_mixture(self, losses, cert):
        return _check_game(*self._game(losses), cert)


@dataclass(frozen=True)
class Mixture:
    """Integer frequencies over reads (lower bound) and actions (upper bound)."""

    reads: tuple
    plans: tuple


def _check_game(regret, divisor, cert):
    def weighted(matrix, support, extreme):
        values = np.zeros(matrix.shape[1], dtype=object)
        total = 0
        used = set()
        for i, count in support:
            if (
                not _integer(i)
                or not _integer(count)
                or not 0 <= i < len(matrix)
                or i in used
                or not 1 <= count <= SCALE
            ):
                raise ValueError("invalid mixture")
            used.add(i)
            values += matrix[i] * int(count)
            total += int(count)
        if not total:
            raise ValueError("empty mixture")
        return Fraction(extreme(values), total * divisor)

    spread = Fraction(regret.max(), divisor)
    low = weighted(regret, cert.reads, min)
    high = weighted(regret.T, cert.plans, max)
    if not 0 <= high - low <= TOLERANCE * spread:
        raise ValueError("uncertified mixture gap")
    return Bounds(low, high, spread)
