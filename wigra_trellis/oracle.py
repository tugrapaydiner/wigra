"""Offline bounds on weighted distortion at a fixed table of row scales.

The oracle uses only the transformed prefix and its prices. Every width
gets its own scale before allocation. This is an audit of code and width
selection in rotated coordinates, without attention or a decoder.
"""

from dataclasses import dataclass

import numpy as np

from . import Trellis, paths, unpack

_U32 = 2.0**-24
_U64 = 2.0**-53


def _down(x):
    return np.maximum(np.nextafter(x, -np.inf), 0.0)


def _up(x):
    return np.where(x == 0, 0.0, np.nextafter(x, np.inf))


def _norm(x):
    """Enclose the square norm of a row difference rounded once in FP64."""
    n = x.shape[1]
    t = (x * x).sum(axis=1, dtype=np.float64)
    margin = 2 * (n + 5) * _U64
    return _down(t * (1 - margin)), _up(t * (1 + margin))


def _bounds(x, bits, span):
    packet = Trellis.encode(x, bits, span=span)
    scale = packet.scales.astype(np.float32)
    # Rerun the relaxed search after refitting the scale. For a zero
    # scale every path represents zero and no relaxation is needed.
    q = np.zeros_like(x)
    np.divide(x, scale, out=q, where=scale != 0)
    _, relaxed = paths(q, bits, span)
    y = unpack(packet.data, packet.width, bits)
    s = scale.astype(np.float64)
    lower, upper = _norm(x - s * y)
    _, drift = _norm(x - s * q)
    n = x.shape[1]
    penalty = 2 * n * 2.0**-149
    headroom = 1 - (n + 3) * _U32
    floor = _down(_down(relaxed.astype(np.float64) * headroom) - penalty)
    length = _down(np.abs(s[:, 0]) * _down(np.sqrt(floor)))
    distance = _down(length - _up(np.sqrt(drift)))
    return np.where(s[:, 0] == 0, lower, _down(distance * distance)), lower, upper


@dataclass(frozen=True)
class Frontier:
    """Outward-rounded row costs. Column zero omits a direction."""

    lower: np.ndarray
    upper: np.ndarray
    encoded_lower: np.ndarray

    def __post_init__(self):
        if (
            self.lower.ndim != 2
            or self.lower.shape != self.upper.shape
            or self.lower.shape != self.encoded_lower.shape
            or self.encoded_lower.dtype != np.float64
            or self.lower.dtype != np.float64
            or self.upper.dtype != np.float64
            or not self.lower.size
            or not 2 <= self.lower.shape[1] <= 7
            or not np.all(np.isfinite(self.upper))
            or not np.all(
                (0 <= self.lower)
                & (self.lower <= self.encoded_lower)
                & (self.encoded_lower <= self.upper)
            )
        ):
            raise ValueError("invalid distortion intervals")


def frontier(x, prices, *, levels=6, span=16):
    """Enclose the best circular code in each cell of a row by width table.

    The input is pre-rotated FP32. Prices are nonnegative FP64 weights on
    total squared error, one per row. Assumes IEEE arithmetic with nearest
    rounding, gradual underflow and a correctly rounded square root.
    """
    a = np.require(x, dtype=np.float32, requirements=["C", "A"])
    price = np.asarray(prices, dtype=np.float64)
    if (
        a.ndim != 2
        or not 1 <= len(a) <= 65536
        or not 16 <= a.shape[1] <= 8192
        or a.shape[1] % 8
        or not np.isfinite(a).all()
        or np.abs(a).max() > 1.0e9
        or not isinstance(levels, int)
        or not 1 <= levels <= 6
        or price.shape != (len(a),)
        or not np.all((price == 0) | ((1e-30 <= price) & (price <= 1e30)))
    ):
        raise ValueError("invalid rows, width or prices")
    tiny = np.array([np.finfo(np.float32).tiny], np.float32)
    if not ((tiny / 2) * 2 == tiny).all():
        raise ArithmeticError("gradual underflow required")
    lower = np.empty((len(a), levels + 1))
    upper = np.empty_like(lower)
    lower[:, 0], upper[:, 0] = _norm(a.astype(np.float64))
    encoded = np.empty_like(lower)
    encoded[:, 0] = lower[:, 0]
    for b in range(1, levels + 1):
        lower[:, b], encoded[:, b], upper[:, b] = _bounds(a, b, span)
    p = price[:, None]
    return Frontier(_down(lower * p), _up(upper * p), _down(encoded * p))


def _advance(old, costs, limit):
    """One min-plus update, keeping both endpoints and an upper witness."""
    width = min(limit + 1, old.shape[1] + costs.shape[1] - 1)
    new = np.full((2, width), np.inf)
    decision = np.zeros(width, dtype=np.int32)
    for choice, column in enumerate(costs.T[:width]):
        last = min(choice + old.shape[1], width)
        target = new[:, choice:last]
        alt = column[:, None] + old[:, : last - choice]
        decision[choice:last][alt[1] < target[1]] = choice
        np.minimum(target, alt, out=target)
    new[0] = _down(new[0])
    new[1] = _up(new[1])
    return new, decision


def _field(table, limit):
    state = np.zeros((2, 1))
    choices = []
    for lo, hi in zip(table.lower, table.upper, strict=True):
        state, choice = _advance(state, np.stack((lo, hi)), limit)
        choices.append(choice.astype(np.uint8))
    return state, choices


def _chosen(table, widths):
    i = np.arange(len(widths))
    lo = table.encoded_lower[i, widths].sum()
    hi = table.upper[i, widths].sum()
    margin = 2 * len(widths) * _U64
    return _down(lo * (1 - margin)), _up(hi * (1 + margin))


@dataclass(frozen=True)
class Certificate:
    """Bounds on the best circular code. The witness uses actual encoder paths."""

    lower: float
    upper: float
    witness: tuple[np.ndarray, ...]


def evaluate(tables, widths):
    """Enclose the realized encoder cost. Widths must index the supplied tables."""
    low = high = 0.0
    for costs, plan in zip(tables, widths, strict=True):
        p = np.asarray(plan)
        if (
            p.shape != (len(costs.lower),)
            or p.dtype.kind not in "iu"
            or np.any(p < 0)
            or np.any(p >= costs.lower.shape[1])
        ):
            raise ValueError("invalid row widths")
        lo, hi = _chosen(costs, p)
        low = _down(low + lo)
        high = _up(high + hi)
    return float(low), float(high)


def certify(tables, capacity, *, floors=None):
    """Bound the best scale-conditioned code under field floors and a shared cap.

    The unit is one bit per position throughout a single row. All rows
    must have equal length for this to correspond to a byte constraint.
    The caller reserves tags, means, scales and protected ranges first.
    """
    tables = tuple(tables)
    if not tables or not isinstance(capacity, int) or capacity < 0:
        raise ValueError("invalid capacity or empty problem")
    maxima = [len(t.lower) * (t.lower.shape[1] - 1) for t in tables]
    floors = (0,) * len(tables) if floors is None else tuple(floors)
    if len(floors) != len(tables) or any(
        not isinstance(f, (int, np.integer)) or not 0 <= f <= max_f
        for f, max_f in zip(floors, maxima, strict=True)
    ):
        raise ValueError("invalid field minima")
    floors = tuple(map(int, floors))
    free = min(capacity, sum(maxima)) - sum(floors)
    if free < 0:
        raise ValueError("infeasible floors")
    state = np.zeros((2, 1))
    history = []
    for table, floor in zip(tables, floors, strict=True):
        totals, steps = _field(table, floor + free)
        state, choice = _advance(state, totals[:, floor:], free)
        history.append((floor, steps, choice))
    k = int(state[1].argmin())
    lower, upper = float(state[0].min()), float(state[1, k])
    if not 0 <= lower <= upper < np.inf:
        raise ArithmeticError("inconsistent or nonfinite bounds")
    witness = []
    for floor, steps, choice in reversed(history):
        extra = int(choice[k])
        k -= extra
        available = extra + floor
        widths = np.empty(len(steps), dtype=np.uint8)
        for i in range(len(steps) - 1, -1, -1):
            b = int(steps[i][available])
            widths[i] = b
            available -= b
        if available:
            raise ArithmeticError("invalid field trace")
        witness.append(widths)
    if k:
        raise ArithmeticError("invalid allocation trace")
    return Certificate(lower, upper, tuple(reversed(witness)))
