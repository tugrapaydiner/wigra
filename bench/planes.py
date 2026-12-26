"""Change the support graph once on the incoming states of the local oracle."""

import argparse
import csv
from pathlib import Path

import numpy as np

from wigra import reference as ref

from .oracle import damage, matrix
from .streams import CASES, generate

GRAPHS = ("star", "matching", "complete")


def compare(task, quota=8, horizon=8, discount=0.9):
    q, k, v, a, b = (x.astype(np.float64) for x in task.inputs(0.985, 1.0))
    t, h, d = q.shape
    total = h * quota
    low, high = quota // 2, min(3 * quota, d)
    state = ref.empty(h, d, d)
    weights = np.ones(d)
    errors = np.zeros((t, 1 + len(GRAPHS), h, d, d))
    active = np.zeros(t, dtype=bool)

    for i in range(t - horizon):
        old = np.array([x.shape[1] for x, _ in state])
        inputs = zip(state, k[i], v[i], a[i], b[i], strict=True)
        candidates = [ref.expand(*args) for args in inputs]
        updated = [
            (pair, weights, pair[0].shape[1] > r, low)
            for pair, r in zip(candidates, old, strict=True)
        ]
        original = [ref.propose(*args) for args in updated]
        # All interventions branch from this state. Only the original policy
        # supplies the history for the next observation.
        state, price = ref.allocate(original, total, high)
        if old.sum() < total or old.min() < low:
            continue
        active[i] = True
        target = matrix(candidates)
        errors[i, 0] = target - matrix(state)
        for j, graph in enumerate(GRAPHS, 1):
            proposals = [ref.sparse(*args, graph) for args in updated]
            branch, cost = ref.allocate(proposals, total, high)
            errors[i, j] = target - matrix(branch)
            measured = np.square(errors[i, j]).sum()
            if not np.isclose(cost, measured, rtol=1e-7, atol=1e-9):
                raise ArithmeticError("sparse action has inconsistent loss")
            if cost > price + 1e-8:
                raise ArithmeticError("loss increased in a larger action set")
            price = cost

    if not active.any():
        raise ValueError("no full-pool observations")
    future = damage(q, k, a, b, errors, horizon, discount)
    costs = np.square(errors).sum((2, 3, 4))
    out = {"decisions": int(active.sum())}
    for j, name in enumerate(("wigra", *GRAPHS)):
        out[name + "_cost"] = float(costs[active, j].sum())
        out[name + "_future"] = float(future[active[:-horizon], j].sum())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--first", type=int, required=True)
    args = parser.parse_args()
    with args.out.open("x", newline="") as out:
        writer = None
        for seed in range(args.first, args.first + args.count):
            for case in CASES:
                task = generate(case, seed, length=256, heads=4, width=32)
                record = {"seed": seed, "case": case, **compare(task)}
                if writer is None:
                    writer = csv.DictWriter(out, list(record), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(record)
            out.flush()
            print("seed", seed, flush=True)
