"""Transparent FP64 specification and local spectral oracle for gated memories.

A state is a list of (X, U) pairs with S = X @ U.T and U.T @ U = I.
A metric is a positive diagonal, one row per head. No future data are used.
"""

from dataclasses import dataclass

import numpy as np


def empty(heads: int, key_dim: int, value_dim: int):
    if min(heads, key_dim, value_dim) < 1:
        raise ValueError("dimensions must be positive")
    return [(np.empty((key_dim, 0)), np.empty((value_dim, 0))) for _ in range(heads)]


def expand(pair, k, v, alpha, beta):
    """Exact write in the represented state, before rank selection."""
    x, u = pair
    p = u.T @ v
    w = v - u @ p
    # A second pass matters when v is almost entirely in span(U).
    correction = u.T @ w
    p += correction
    w -= u @ correction
    a = alpha * x + np.outer(k, beta * (p - alpha * (k @ x)))
    rho = np.linalg.norm(w)
    if (
        beta != 0
        and k.any()
        and u.shape[1] < len(v)
        and rho > 1e-12 * np.linalg.norm(v)
    ):
        a = np.column_stack((a, (beta * rho) * k))
        u = np.column_stack((u, w / rho))
    return a, u


@dataclass
class Proposal:
    """Cumulative cost prefixes index states, which can use different axes."""

    states: list
    costs: list[float]
    deferred: bool = False


def propose(pair, metric, grew, lower, pivots=1):
    """Pair the residual with incumbents, then allow one donation."""
    if pivots < 1:
        raise ValueError("at least one pivot is required")
    x, u = pair
    n = x.shape[1]
    options = Proposal([pair], [], bool(grew and n <= lower))
    if options.deferred:
        lower = n - 1
    if n <= lower:
        return options
    norms = np.sum(metric[:, None] * x**2, axis=0)
    if grew and n > 1:
        x, u = [mat.copy() for mat in pair]
        for i in range(pivots):
            best = np.inf
            for j in range(n - 1):
                cross = (metric * x[:, j]) @ x[:, -1]
                eig, vec = np.linalg.eigh([[norms[j], cross], [cross, norms[-1]]])
                if eig[0] < best:
                    best = eig[0]
                    winner = j
                    axis = vec[:, 1]
            # In an exactly isotropic plane preserve the incumbent.
            if norms[winner] == norms[-1] and (metric * x[:, winner]) @ x[:, -1] == 0:
                axis = np.array([1.0, 0.0])
            for mat in (x, u):
                block = mat[:, [winner, -1]]
                mat[:, winner] = block @ axis
                if pivots > 1:
                    mat[:, -1] = block @ np.array([-axis[1], axis[0]])
            if n == 2 or best <= 0 or (i > 0 and best >= 0.999999 * norms[-1]):
                break
            if i + 1 < pivots:
                norms = np.sum(metric[:, None] * x**2, axis=0)
        x, u = x[:, :-1], u[:, :-1]
        options.costs.append(max(0.0, float(best)))
        options.states.append((x, u))
        norms = np.sum(metric[:, None] * x**2, axis=0)
    if x.shape[1] > lower:
        j = int(norms.argmin())
        options.costs.append(float(norms[j]))
        options.states.append((np.delete(x, j, axis=1), np.delete(u, j, axis=1)))
    return options


def sparse(pair, metric, grew, lower, graph="matching"):
    """Optimize one and two removals separately on a support graph.

    This small-problem specification enumerates disjoint cuts in order
    of price. The native solver only examines a linear number of offers.
    """
    x, u = pair
    n = x.shape[1]
    if graph not in ("star", "matching", "complete"):
        raise ValueError("unknown support graph")
    options = Proposal([pair], [], bool(grew and n <= lower))
    floor = min(lower, n - int(grew))
    if n <= floor:
        return options
    edges = []
    if grew or graph != "star":
        edges = [(i, n - 1) for i in range(n - 1)]
    if graph == "matching":
        edges += [(i, i + 1) for i in range(0, n - 2, 2)]
    if graph == "complete":
        edges += [(i, j) for j in range(1, n - 1) for i in range(j)]
    price = []
    axes = []
    if edges:
        planes = x.T[np.asarray(edges)]
        blocks = (planes * metric) @ planes.transpose(0, 2, 1)
        values, vectors = np.linalg.eigh(blocks)
        price.extend(np.maximum(values[:, 0], 0.0))
        axes = vectors[:, :, 1]
        axes[values[:, 0] == values[:, 1]] = [1, 0]
    edges.extend((i, i) for i in range(n))
    price.extend(np.sum(metric[:, None] * x**2, axis=0))
    order = sorted(range(len(edges)), key=price.__getitem__)

    def reduced(*cuts):
        keep = np.ones(n, dtype=bool)
        matrices = x.copy(), u.copy()
        for index in cuts:
            i, j = edges[index]
            keep[j] = False
            if i != j:
                for a in matrices:
                    a[:, i] = a[:, [i, j]] @ axes[index]
        return tuple(a[:, keep] for a in matrices)

    best = order[0]
    options.states.append(reduced(best))
    options.costs.append(float(price[best]))
    if not grew or n < floor + 2:
        return options
    joint = np.inf
    for pos, a in enumerate(order):
        if 2 * price[a] >= joint:
            break
        i, j = edges[a]
        for b in order[pos + 1 :]:
            if price[a] + price[b] >= joint:
                break
            if i not in edges[b] and j not in edges[b]:
                joint = price[a] + price[b]
                choice = a, b
                break
    options.states.append(reduced(*choice))
    options.costs.append(float(joint - price[best]))
    return options


def allocate(options, budget, upper):
    """Cheapest feasible marginal losses first. Indices break exact ties."""
    counts = np.array([p.states[0][0].shape[1] for p in options])
    drops = np.maximum(0, counts - upper)
    need = max(0, int(counts.sum() - drops.sum() - budget))
    offers = []
    for h, p in enumerate(options):
        if drops[h] > len(p.costs):
            raise ValueError("infeasible upper bound")
        for i in range(drops[h], len(p.costs)):
            # Preserve nesting even at rounding-level eigenvalue ties.
            offers.append((p.deferred, max(p.costs[: i + 1]), h, i))
    if need > len(offers):
        raise ValueError("infeasible rank budget")
    for _, _, h, _ in sorted(offers)[:need]:
        drops[h] += 1
    loss = sum(sum(p.costs[:d]) for p, d in zip(options, drops))
    return [p.states[d] for p, d in zip(options, drops)], float(loss)


def spectral(expanded, metric, budget, lower, upper):
    """Unrestricted rank allocation on the SAME incoming states, in FP64."""
    options = []
    floors = np.broadcast_to(lower, (len(expanded),))
    for (x, u), weight, floor in zip(expanded, metric, floors, strict=True):
        root = np.sqrt(weight)[:, None]
        left, s, rot = np.linalg.svd(root * x, full_matrices=False)
        left = (left * s) / root
        right = u @ rot.T
        states = [
            (left[:, :r], right[:, :r])
            for r in range(len(s), min(floor, len(s)) - 1, -1)
        ]
        options.append(Proposal(states, list(s[floor:][::-1] ** 2)))
    return allocate(options, budget, upper)


def step(
    state,
    q,
    k,
    v,
    alpha,
    beta,
    budget,
    *,
    lower=1,
    upper=None,
    metric=None,
    oracle=False,
    pivots=1,
):
    """Advance all heads. Return current reads, new factors and local loss."""
    q, k, v, alpha, beta = (np.asarray(a, np.float64) for a in (q, k, v, alpha, beta))
    h = len(state)
    if h < 1 or k.ndim != 2 or v.ndim != 2 or k.shape[0] != h or v.shape[0] != h:
        raise ValueError("one vector per head is required")
    if q.shape != k.shape or alpha.shape != (h,) or beta.shape != (h,):
        raise ValueError("invalid query or gate shape")
    if upper is None:
        upper = min(k.shape[1], v.shape[1])
    if lower < 0 or lower > upper or budget < h * lower:
        raise ValueError("infeasible rank limits")
    metric = np.ones_like(k) if metric is None else np.asarray(metric, np.float64)
    if (
        metric.shape != k.shape
        or not np.all(metric > 0)
        or not np.isfinite(metric).all()
    ):
        raise ValueError("expected positive finite diagonal weights")
    expanded = [expand(*args) for args in zip(state, k, v, alpha, beta)]
    y = np.stack([(q[i] @ x) @ u.T for i, (x, u) in enumerate(expanded)])
    if oracle:
        # Relax the transfer limit while protecting the same attained floors.
        floors = [min(lower, pair[0].shape[1]) for pair in state]
        new, loss = spectral(expanded, metric, budget, floors, upper)
    else:
        choices = [
            propose(
                pair, metric[i], pair[0].shape[1] > state[i][0].shape[1], lower, pivots
            )
            for i, pair in enumerate(expanded)
        ]
        new, loss = allocate(choices, budget, upper)
    return y, new, loss
