"""Measure local rank regret and its relationship to future open-loop reads."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from wigra import reference as ref

from .streams import CASES, generate


def matrix(pairs):
    return np.stack([x @ u.T for x, u in pairs])


def damage(queries, keys, alpha, beta, errors, horizon, discount):
    """Assess perturbations after the allocation trajectory is complete.

    A discarded component is propagated with the *same* subsequent writes
    in both systems, without introducing any further compression errors.
    """
    n = len(queries) - horizon
    out = np.zeros((n, errors.shape[1], errors.shape[2]))
    for delay in range(1, horizon + 1):
        q = queries[delay : delay + n]
        for j in range(delay, 0, -1):
            k = keys[j : j + n]
            q = alpha[j : j + n, :, None] * (
                q - beta[j : j + n, :, None] * k * (k * q).sum(2, keepdims=True)
            )
        delta = np.einsum("thk,tahkv->tahv", q, errors[:n])
        out += discount ** (delay - 1) * np.square(delta).sum(3)
    return out


def measure(task, quota, horizon=8, discount=0.9):
    q, k, v, a, b = (x.astype(np.float64) for x in task.inputs(0.985, 1.0))
    t, h, d = q.shape
    total = h * quota
    low, high = quota // 2, min(3 * quota, d)
    state = ref.empty(h, d, d)
    weights = np.ones((h, d))
    errors = np.zeros((t, 3, h, d, d))
    active = np.zeros((t, h), bool)
    moves = 0
    for i in range(t):
        inputs = zip(state, k[i], v[i], a[i], b[i], strict=True)
        candidates = [ref.expand(*args) for args in inputs]
        grow = [
            int(x.shape[1] > p[0].shape[1])
            for (x, _), p in zip(candidates, state, strict=True)
        ]
        proposals = [
            ref.propose(pair, weights[j], grow[j], low)
            for j, pair in enumerate(candidates)
        ]
        selected, price = ref.allocate(proposals, total, high)
        ideal, bound = ref.spectral(candidates, weights, total, low, high)
        old = np.array([x.shape[1] for x, _ in state])
        if old.sum() == total and old.min() >= low:
            # Compare to no transfer at precisely the incoming widths of
            # WIGRA. This is a one-action intervention, not a competing run.
            stay = [p.states[g] for p, g in zip(proposals, grow, strict=True)]
            target = matrix(candidates)
            errors[i] = np.stack([target - matrix(s) for s in (selected, stay, ideal)])
            loss = np.square(errors[i]).sum((1, 2, 3))
            if not np.allclose(loss[[0, 2]], [price, bound], rtol=1e-7, atol=1e-9):
                raise ArithmeticError("local loss disagrees with represented states")
            if loss[0] > loss[1] + 1e-8 or loss[0] < loss[2] - 1e-8:
                raise ArithmeticError("local oracle inequality violated")
            active[i] = True
            new = np.array([x.shape[1] for x, _ in selected])
            if i < t - horizon:
                moves += int((new - old).clip(min=0).sum())
        state = selected

    realized = damage(q, k, a, b, errors, horizon, discount)
    valid = active[:-horizon]
    if not valid.any():
        raise ValueError("no full-pool observations")
    costs = np.square(errors[:-horizon]).sum((3, 4))
    idx = (costs[:, 1] > 1.0e-12) & valid
    correlation = (
        float(spearmanr(costs[:, 1][idx], realized[:, 1][idx]).statistic)
        if idx.sum() > 2
        else None
    )
    summary = {
        "decisions": int(valid[:, 0].sum()),
        "transfers": moves,
        "spearman": correlation,
    }
    for i, policy in enumerate(("wigra", "stay", "oracle")):
        summary[policy + "_cost"] = float(costs[:, i][valid].sum())
        summary[policy + "_future"] = float(realized[:, i][valid].sum())
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--first", type=int, required=True)
    args = p.parse_args()
    with args.out.open("x", newline="") as out:
        writer = None
        for seed in range(args.first, args.first + args.count):
            for case in CASES:
                task = generate(case, seed, length=256, heads=4, width=32)
                result = {"seed": seed, "case": case, **measure(task, 8)}
                if writer is None:
                    writer = csv.DictWriter(out, list(result), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(result)
            out.flush()
            print("seed", seed, flush=True)
