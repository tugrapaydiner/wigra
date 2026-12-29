"""Compare causal cuts and one-step alternatives on identical incoming states."""

import numpy as np

from bench.replica import decode, encode, solve
from bench.ritz_replica import Replica, _cut, rays

LAYERS = (0, 4, 9, 14, 19, 23)
WRITES = (63, 127, 191, 255, 319, 383, 447, 503)
HORIZON = 8


def minimum(cost, total):
    """Exact sum with zero, one or two removals and no convexity assumption."""
    if cost.ndim != 2 or cost.shape[1] != 3 or not 0 <= total <= 2 * len(cost):
        raise ValueError("infeasible allocation dimensions")
    values = np.full(total + 1, np.inf)
    values[0] = 0.0
    for row in cost:
        new = values + row[0]
        for j in (1, 2):
            if j <= total:
                np.minimum(new[j:], values[:-j] + row[j], out=new[j:])
        values = new
    if not np.isfinite(values[-1]):
        raise ArithmeticError("no feasible path")
    return float(values[-1])


def spectral(x, metric, n, limit):
    """Lower certificate, unrestricted spectral costs and two-vector costs."""
    h, w, _ = x.shape
    lower = np.zeros((h, 3))
    best = np.zeros_like(lower)
    upper = np.zeros_like(lower)
    vectors = np.zeros((h, w, 2))
    ids = np.flatnonzero(limit > 0)
    if len(ids):
        costs, vectors[ids] = rays(x[ids], metric[ids], n[ids])
        upper[ids, 1:] = costs.cumsum(1)
    for i in ids:
        k = int(n[i])
        a = x[i, :k] * np.sqrt(metric[i])
        g = a @ a.T
        eigen = np.maximum(0, np.linalg.eigvalsh(g))
        best[i, 1:] = np.cumsum(eigen[:2])
        ridge = 1.0e-4 * max(1.0, g.diagonal()[:-1].mean())
        trace = np.sum(1.0 / (eigen + ridge))
        lower[i, 1:] = np.maximum(
            0.0, np.array([1.0, 4.0]) / trace - ridge * np.array([1.0, 2.0])
        )
        if upper[i, 1] + ridge > (k / trace) * (1.0 + 1.0e-7) + 1.0e-11:
            raise ArithmeticError("first removal outside trace bound")
    valid = np.arange(3) <= limit[:, None]
    for table in (lower, best, upper):
        table[~valid] = np.inf
    return lower, best, upper, vectors


def _amounts(v, q):
    return (v * q[..., None]).sum(1)


def _normalize(y, eps):
    y = y - y.mean(1, keepdims=True)
    return y / np.sqrt((y * y).mean(1, keepdims=True) + eps)


def future(base, window, gates, eps):
    """Total transitions between this write and each subsequent query."""
    q, k, v, decay, left, right = window
    projected = []
    for j in range(len(q)):
        read = q[j]
        for r in reversed(range(j + 1)):
            read = decay[r] * read + right[r] * np.sum(left[r] * read, 1, keepdims=True)
        projected.append(read)
    target = []
    for j in range(len(q)):
        old = _amounts(base, right[j])
        base = base * decay[j, ..., None] + left[j, ..., None] * old[:, None, :]
        base += k[j, ..., None] * v[j, :, None, :]
        target.append(_amounts(base, q[j]))
    target = np.stack(target).transpose(1, 0, 2)
    reference = np.stack(
        [_normalize(a, eps) for a in target.transpose(1, 0, 2)]
    ).transpose(1, 0, 2)
    a = np.stack(projected).transpose(1, 0, 2)

    def evaluate(error):
        y = target + a @ error
        y -= y.mean(2, keepdims=True)
        y /= np.sqrt((y * y).mean(2, keepdims=True) + eps)
        return ((y - reference) ** 2 * gates.transpose(1, 0, 2)).mean((1, 2))

    return evaluate


def read_costs(cell, snapshot, vectors, limit, window, gates, eps):
    """Requantize the residual for each action and then freeze later writes."""
    x, u, n, _, _, core, _ = snapshot
    residual = x.transpose(0, 2, 1) @ u
    original = np.concatenate((core.transpose(0, 2, 1), residual), axis=2)
    base = (original @ cell.synthesis) / cell.key[:, :, None]
    evaluate = future(base, window, gates, eps)
    current = x.copy()
    basis = u.copy()
    cost = np.full((cell.h, 3), np.inf)
    for drop in range(3):
        ids = np.flatnonzero(limit >= drop)
        if not len(ids):
            continue
        if drop:
            next_vector = vectors[ids, :, 1] if drop == 1 else None
            a, b = current[ids], basis[ids]
            _cut(a, b, vectors[ids, :, drop - 1], n[ids] - drop + 1, next_vector)
            current[ids], basis[ids] = a, b
            if next_vector is not None:
                vectors[ids, :, 1] = next_vector
        keep = np.arange(x.shape[1]) < n[:, None] - drop
        keys = np.zeros_like(x)
        keys[keep] = decode(encode(current[keep]))
        values = np.zeros_like(u)
        values[keep] = decode(encode(basis[keep], unit=True))
        error = (keys.transpose(0, 2, 1) @ values - residual) @ cell.synthesis[
            :, cell.core :
        ]
        cost[ids, drop] = evaluate(error / cell.key[:, :, None])[ids]
    return cost


def assess(cell, snapshot, window, gates, eps):
    x, _u, n, grow, write, _, after = snapshot
    previous = n - grow
    floor = cell.floor
    # Every eligible addition and donation changes charge by just one.
    additions = grow & (previous >= floor)
    total = int(np.maximum(n, floor).sum() - cell.slots)
    if total != additions.sum():
        raise ArithmeticError("audit requires a full reserved pool")
    limit = (n > floor).astype(int) + (grow & (previous > floor))
    lower, best, upper, vectors = spectral(x, cell.metric, n, limit)
    multiplier = cell.weights * ((cell.quota + 0.5) / (previous + 0.5)) ** 3
    lower, best, upper = [a * multiplier[:, None] for a in (lower, best, upper)]
    chosen = n - after
    ids = np.arange(cell.h)
    if chosen.sum() != total or np.any(chosen > limit) or np.any(chosen < 0):
        raise ArithmeticError("invalid observed removals")
    selected = float(upper[ids, chosen].sum())
    actual = minimum(upper, total)
    if not np.isclose(selected, actual, rtol=1.0e-8, atol=1.0e-11):
        raise ArithmeticError("greedy and enumerated costs differ")
    certificate = minimum(lower, total)
    unrestricted = minimum(best, total)
    if (
        not certificate - 1.0e-8 * max(unrestricted, 1.0)
        <= unrestricted
        <= actual + 1.0e-8 * max(actual, 1.0)
    ):
        raise ArithmeticError("oracle outside analytic bracket")
    # The same rotations are available to the energy-only pricing control.
    first = np.where(additions, write * multiplier, upper[:, 1])
    second = np.full(cell.h, np.inf)
    two = limit > 1
    second[two] = np.maximum(first[two], upper[two, 2] - upper[two, 1])
    energy = solve(np.maximum(n, floor), first, second, cell.slots, cell.w)
    frozen = additions.astype(np.int32)
    costs = read_costs(cell, snapshot, vectors, limit, window, gates, eps)
    measured = {
        label: float(costs[ids, plan].sum())
        for label, plan in (("chosen", chosen), ("energy", energy), ("frozen", frozen))
    }
    hindsight = minimum(costs, total)
    if not all(np.isfinite(v) for v in measured.values()) or any(
        hindsight > v * (1.0 + 1.0e-9) + 1.0e-12 for v in measured.values()
    ):
        raise ArithmeticError("invalid future losses")
    return dict(
        removals=total,
        transfers=int(np.sum(chosen > frozen)),
        energy_changes=int(np.count_nonzero(energy != chosen)),
        lower=certificate,
        spectral=unrestricted,
        projected=actual,
        frozen_price=float(upper[ids, frozen].sum()),
        **measured,
        hindsight=hindsight,
    )


class Audit(Replica):
    """Save decision-time inputs without passing the layer's future to the solver."""

    def reset(self):
        super().reset()
        self.t = 0
        self.snapshots = {}

    def _project(self, x, u, count, grow, write):
        index = self.t
        self.t += 1
        if index in WRITES:
            data = (
                x.copy(),
                u.copy(),
                count.copy(),
                grow.copy(),
                write.copy(),
                decode(self.core_state),
            )
        after = super()._project(x, u, count, grow, write)
        if index in WRITES:
            self.snapshots[index] = (*data, after.copy())
        return after

    def analyze(self, inputs, importance, eps):
        if tuple(self.snapshots) != WRITES or len(inputs[0]) < WRITES[-1] + 1 + HORIZON:
            raise ValueError("incomplete probe stream")
        for t, row in self.snapshots.items():
            span = slice(t + 1, t + 1 + HORIZON)
            window = tuple(a[span].astype(np.float64) for a in inputs)
            yield t, assess(self, row, window, importance[span].astype(np.float64), eps)
        self.snapshots.clear()
