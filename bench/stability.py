"""Check head price sensitivity against the complete packed allocation menu."""

from fractions import Fraction

import numpy as np

from wigra.stability import certify

from .pricing import metric, minimize
from .replay import arguments, checkpoints, evaluate, losses

PERCENT = (1, 5, 20)


def regrets(costs, choice):
    """Exact maximum excess cost over independent relative price intervals.

    Convert binary64 costs to integers in common units. At each radius
    the adversary and the competing allocation both maximize excess loss.
    Maximizing over prices first leaves an additive allocation problem.
    """
    items = [
        [float(v).as_integer_ratio() if np.isfinite(v) else None for v in row]
        for row in costs
    ]
    scale = max(v[1] for row in items for v in row if v is not None)
    gaps = []
    for row, current in zip(items, choice, strict=True):
        values = [None if v is None else v[0] * (scale // v[1]) for v in row]
        gaps.append(
            [(j, values[current] - v) for j, v in enumerate(values) if v is not None]
        )
    need = int(sum(choice))
    for pct in PERCENT:
        best = {0: 0}
        for row in gaps:
            after = {}
            for j, gap in row:
                gain = 100 * gap + pct * abs(gap)
                for i, value in best.items():
                    k = i + j
                    if k <= need and (k not in after or value + gain > after[k]):
                        after[k] = value + gain
            best = after
        yield pct, Fraction(best[need], 100 * scale)


def decision(cell):
    s = cell.last
    _, root = metric(cell)
    table = losses(s, root, cell)
    need = int(s["count"].sum() - cell.capacity)
    chosen = minimize(table, need)
    static = minimize(table / s["sensitivity"][:, None], need)
    proof = certify(table, chosen)
    if proof.margin < 0:
        raise ArithmeticError("numerical allocation failed exact optimality check")
    previous = certify(table, s["chosen"])
    result = {
        "decisions": 1,
        "revised": int(np.any(chosen != s["chosen"])),
        "suboptimal": int(previous.margin < 0),
        "static_changed": int(np.any(chosen != static)),
        "forecast_packet": float(table[np.arange(cell.h), chosen].sum()),
        "radius_sum": float(proof.margin),
        "three": int(len(proof.exchange) == 3),
    }
    for pct, regret in regrets(table, chosen):
        robust = proof.margin >= Fraction(pct, 100)
        if regret < 0 or robust != (regret == 0):
            raise ArithmeticError("exchange certificate disagrees with full menu")
        result[f"stable_{pct}"] = int(robust)
        result[f"regret_{pct}"] = float(regret)
    return result


def sensitivity(cell, inputs, gate, scale):
    totals = {}
    for _ in checkpoints(cell, inputs, gate):
        for key, value in decision(cell).items():
            totals[key] = totals.get(key, 0) + value
    if not totals:
        raise ArithmeticError("pool never saturated")
    return totals


if __name__ == "__main__":
    evaluate(arguments(), sensitivity)
