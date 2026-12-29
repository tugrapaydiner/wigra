"""Conditional worst-case attention error for values shared across readers.

One source, one branch, common appended keys and identical masks. A future
query or key makes this a hindsight calculation. Supplying scenarios from
the prefix permits a causal comparison within that scenario library.
"""

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

import numpy as np


def _array(x, rank):
    raw = np.asarray(x)
    if raw.dtype.kind not in "iuf" or raw.ndim != rank or not raw.size:
        raise ValueError("expected a nonempty real array")
    x = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite input")
    return x


def _normalize(logits):
    peak = logits.max(axis=1)
    exp = np.exp(logits - peak[:, None])
    total = exp.sum(axis=1)
    return exp / total[:, None], peak + np.log(total)


def causal_rows(query, prefix, decoded, keys, radius):
    """Return A, B for a read change A + B @ V with unit-ball rows of V.

    query[time, reader, coordinate] includes all consumers of this KV
    source, with position and logit scaling already applied. prefix and
    decoded are (K, V) pairs with tokens on axis zero. Appended key i is
    visible starting at time i. Its unknown value has norm at most radius[i]
    (or use one common scalar radius).
    """
    q = _array(query, 3)
    steps, heads, width = q.shape
    keys = _array(keys, 2)
    if keys.shape != (steps, width):
        raise ValueError("one appended key required at each time")
    r = _array(radius, np.ndim(radius))
    if r.shape not in ((), (steps,)) or (r < 0).any():
        raise ValueError("invalid value radii")
    q = q.reshape(-1, width)
    scores = q @ keys.T
    scores[np.arange(steps * heads)[:, None] // heads < np.arange(steps)] = -np.inf
    prob, tail = _normalize(scores)

    def history(pair):
        k, v = (_array(x, 2) for x in pair)
        if k.shape != (len(v), width):
            raise ValueError("incompatible key and value shapes")
        p, log_mass = _normalize(q @ k.T)
        return p @ v, log_mass

    old, z = history(prefix)
    new, w = history(decoded)
    if old.shape != new.shape:
        raise ValueError("changed value width")

    def share(x):
        return np.exp(-np.logaddexp(0.0, -x))

    # Compute alpha_old - alpha_new without subtracting two numbers near 1.
    hi, lo = np.maximum(z, w), np.minimum(z, w)
    mass = share(hi - tail) * share(tail - lo) * -np.expm1(lo - hi)
    change = np.copysign(mass, z - w)
    a = share(w - tail)[:, None] * (new - old) - change[:, None] * old
    b = change[:, None] * prob * r
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ArithmeticError("invalid attention coefficients")
    return a, b


@dataclass(frozen=True)
class Risk:
    lower: float
    upper: float
    grouped: float
    separate: float
    witness: np.ndarray
    sweeps: int


def _unit(x):
    sizes = np.linalg.norm(x, axis=1)
    y = x / np.where(sizes > 0, sizes, 1)[:, None]
    y[sizes == 0, 0] = 1
    return y


def _realize(w, s, g):
    # Preserve the Gram matrix of the lifted rows. Rotate the factor to
    # maximize the linear term in the original value dimension.
    factor = np.linalg.qr(np.column_stack((w, s)).T, mode="r").T
    left, _, right = np.linalg.svd(factor.T @ g, full_matrices=False)
    return _unit(factor @ (left @ right))


def bound(a, b, *, sweeps=12, rtol=1e-9):
    """Bound max ||A + B V||_F². Return a feasible array of unit directions.

    B has one column per unknown value and one sign per row. The grouped
    upper bound is within 4/3 when value width covers the suffix length.
    For narrower vectors use the 3/2 bound without the lifted refinement.
    Guarantees are in real arithmetic. Calculations here use float64.
    """
    a, b = _array(a, 2), _array(b, 2)
    if len(a) != len(b) or np.any((b.min(1) < 0) & (b.max(1) > 0)):
        raise ValueError("expected sign-consistent coefficients per reader")
    if (
        isinstance(sweeps, (bool, np.bool_))
        or not isinstance(sweeps, Integral)
        or sweeps < 0
        or not 0 < rtol < 1
    ):
        raise ValueError("invalid refinement settings")

    # Rescale before squaring. The objective is homogeneous of degree two.
    scale = float(max(np.abs(a).max(), np.abs(b).max())) or 1.0
    a, b = a / scale, b / scale
    rows, width = b.shape[1], a.shape[1]
    g = b.T @ a
    c = float((a * a).sum())
    mass = np.abs(b.sum(axis=1))
    total = float(mass @ mass)
    linear = float(np.linalg.norm(g, axis=1).sum())
    base = c + total
    separate = float(np.square(np.linalg.norm(a, axis=1) + mass).sum())
    upper = grouped = base + 2 * linear
    if not np.isfinite(grouped + separate):
        raise ArithmeticError("risk overflow")

    common = _unit(g.sum(0, keepdims=True))
    y = _unit(g)
    p = float(np.square(b @ y).sum())
    lower = base + 2 * float(np.linalg.norm(g.sum(0)))
    witness = np.repeat(common, rows, axis=0)
    if c + p + 2 * linear > lower:
        lower, witness = c + p + 2 * linear, y

    best = None
    count = 0
    if rows <= width and lower < upper:
        t = 1.0 if linear >= total - p else linear / (total - p)
        value = base + 2 * linear * t - (total - p) * t * t
        if value > lower:
            lower = value
            best = t * y, np.full(rows, np.sqrt(1 - t * t))
        if sweeps and upper - lower > rtol * grouped:
            h = b.T @ b
            c += float(h.trace())
            np.fill_diagonal(h, 0)
            w = np.zeros_like(g)
            s = np.ones(rows)
            mu = max(np.finfo(float).tiny, grouped * rtol / (4 * rows))
            for count in range(1, sweeps + 1):
                for i in range(rows):
                    v = g[i] + h[i] @ w
                    z = mu + h[i] @ s
                    length = np.hypot(np.linalg.norm(v), z)
                    w[i], s[i] = v / length, z / length
                lam = (h @ s + mu) / s
                hw = h @ w
                kw = lam[:, None] * w - hw
                dual = c + lam.sum() + (w * kw).sum()
                dual += 2 * np.linalg.norm(g - kw, axis=1).sum()
                value = c + ((2 * g + hw) * w).sum() + s @ h @ s
                if value > lower:
                    lower, best = float(value), (w.copy(), s.copy())
                upper = min(upper, float(dual))
                if upper - lower <= rtol * grouped:
                    break

    if best is not None:
        witness = _realize(*best, g)
    actual = float(np.square(a + b @ witness).sum())
    if (
        not np.isfinite(actual)
        or actual + 1e-10 * grouped < lower
        or actual > upper + 1e-10 * grouped
    ):
        raise ArithmeticError("inconsistent primal and dual costs")

    def unscale(x):
        y = x * scale * scale
        if not np.isfinite(y) or (x > 0 and y == 0):
            raise ArithmeticError("unrepresentable risk")
        return y

    return Risk(
        unscale(actual),
        unscale(max(actual, upper)),
        unscale(grouped),
        unscale(separate),
        witness,
        count,
    )


@dataclass(frozen=True)
class Allocation:
    lower: float
    upper: float
    cost: int
    choices: tuple[int, ...]


def allocate(menus, capacity):
    """Combine source menus of (integer charge, Risk) under one cap.

    Each source chooses one key/value pair. The two endpoints bound the
    minimum worst-case loss over deterministic plans. Different sources
    have independently selectable unknown values.
    """

    def check(v):
        if not isinstance(v, Integral) or isinstance(v, bool) or v < 0:
            raise ValueError("expected a nonnegative integer charge")
        return int(v)

    capacity = check(capacity)
    # Compare exact sums of the supplied binary64 endpoints.
    layer = {0: (0, 0, ())}
    for menu in menus:
        new = {}
        for i, (charge, risk) in enumerate(menu):
            charge = check(charge)
            if not 0 <= risk.lower <= risk.upper < np.inf:
                raise ValueError("invalid risk interval")
            low = Fraction(float(risk.lower))
            high = Fraction(float(risk.upper))
            for used, (lo, hi, path) in layer.items():
                cost = used + charge
                if cost > capacity:
                    continue
                left, right, seq = new.get(cost, (np.inf, np.inf, ()))
                val = min((right, seq), (hi + high, (*path, i)))
                new[cost] = (min(left, lo + low), *val)
        if not new:
            raise ValueError("infeasible menus")
        layer = new
    lower = min(v[0] for v in layer.values())
    upper, cost, choices = min((hi, k, seq) for k, (_, hi, seq) in layer.items())
    return Allocation(float(lower), float(upper), cost, choices)
