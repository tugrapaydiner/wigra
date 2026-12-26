"""Separate rank limits, menu restrictions and rounding on RWKV residuals."""

import numpy as np

from .replay import arguments, checkpoints, evaluate, exact, losses, probes


def minimize(loss, removals):
    """Exact, independent dynamic program with reconstruction of one minimum."""
    prev = np.full(removals + 1, np.inf)
    prev[0] = 0
    history = []
    for row in loss:
        options = np.full((len(row), len(prev)), np.inf)
        for j in range(min(removals + 1, len(row))):
            options[j, j:] = prev[: len(prev) - j] + row[j]
        history.append(options.argmin(0))
        prev = options.min(0)
    if not np.isfinite(prev[-1]):
        raise ArithmeticError("infeasible packed menu")
    choice = np.empty(len(loss), dtype=int)
    for i in reversed(range(len(loss))):
        choice[i] = history[i][removals]
        removals -= choice[i]
    if removals or not np.isclose(loss[np.arange(len(loss)), choice].sum(), prev[-1]):
        raise ArithmeticError("incorrect reconstruction")
    return choice


def spectral_bounds(s, root, valid, cell):
    """Best global residual approximation, with and without transfer limits."""
    target = (
        s["x"].swapaxes(1, 2) @ s["u"] + s["z"][:, :, None] * s["direction"][:, None, :]
    )
    energy = np.linalg.svd(root @ target, compute_uv=False) ** 2
    pool = energy[:, cell.floor : cell.maximum]
    discard = cell.h * cell.maximum - cell.capacity
    global_min = np.sort(pool.ravel())[:discard].sum() + energy[:, cell.maximum :].sum()
    tail = np.column_stack(
        (np.cumsum(energy[:, ::-1], axis=1)[:, ::-1], np.zeros(cell.h))
    )
    widths = s["count"][:, None] - np.arange(3)
    table = tail[np.arange(cell.h)[:, None], widths.clip(min=0)]
    local_min = exact(
        np.where(valid, table, np.inf), int(s["count"].sum() - cell.capacity)
    )
    return global_min, local_min


def metric(cell):
    s = cell.last
    ratio = (
        (cell.fixed + 0.5) / (s["previous"] + 0.5) if cell.anchor else np.ones(cell.h)
    )
    w = cell.metric * (s["sensitivity"] * ratio)[:, None]
    root = np.sqrt(w)[:, :, None] * np.eye(cell.d)
    return ratio, root


def decide(cell):
    """All decisions use only the current write and calibrated statistics."""
    s = cell.last
    ratio, root = metric(cell)
    unrounded = losses(s, root, cell, unrounded=True)
    forecast = losses(s, root, cell)
    need = int(s["count"].sum() - cell.capacity)
    choice = {
        "plane": s["chosen"],
        "packet": minimize(forecast, need),
        "unanchored": minimize(forecast / ratio[:, None], need),
        "stay": s["grow"].astype(int),
    }
    valid = np.isfinite(forecast)
    free, limited = spectral_bounds(s, root, valid, cell)
    triples = forecast[valid.all(1)]
    nonconvex = np.diff(triples, n=2, axis=1) < 0
    result = {
        "decisions": 1,
        "revised": int(np.any(choice["packet"] != choice["plane"])),
        "triples": len(triples),
        "nonconvex": int(nonconvex.sum()),
        "spectral": float(free),
        "limited": float(limited),
        "menu": exact(unrounded, need),
        "unrounded": float(unrounded[np.arange(cell.h), s["chosen"]].sum()),
    }
    ids = np.arange(cell.h)
    for name in ("packet", "plane", "stay"):
        result["forecast_" + name] = float(forecast[ids, choice[name]].sum())
    best = result["forecast_packet"]
    tolerance = 1e-9 * (1 + best)
    if (
        free > limited + tolerance
        or limited > min(best, result["menu"]) + tolerance
        or result["menu"] > result["unrounded"] + tolerance
        or best > min(result["forecast_plane"], result["forecast_stay"]) + tolerance
    ):
        raise ArithmeticError("causal bound violated")
    return choice, result


def compare_prices(cell, inputs, gate, scale):
    total = {}
    for t in checkpoints(cell, inputs, gate):
        choice, scores = decide(cell)
        future = losses(cell.last, probes(inputs, scale, t), cell)
        optimum = exact(future, int(cell.last["count"].sum() - cell.capacity))
        scores["hindsight"] = optimum
        for name, x in choice.items():
            value = float(future[np.arange(cell.h), x].sum())
            if not np.isfinite(value) or value < optimum - 1e-9 * (1 + value):
                raise ArithmeticError("hindsight bound violated")
            scores["future_" + name] = value
        for k, v in scores.items():
            total[k] = total.get(k, 0) + v
    if not total:
        raise ArithmeticError("pool never saturated")
    return total


if __name__ == "__main__":
    evaluate(arguments(), compare_prices)
