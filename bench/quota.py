"""A strong static control. Fit nonuniform head quotas on calibration articles."""

import argparse
from pathlib import Path

import numpy as np
import torch

from wigra import matrix, memory, row_bytes, subspace
from wigra.rwkv import RWKV7

from .corpus import streams


def optimal_quotas(cost, total, lower):
    """Exact multiple-choice knapsack on a table of per-rank costs."""
    h, n = cost.shape
    if total < lower * h or total > (n - 1) * h:
        raise ValueError("infeasible budget")
    prev = np.full(total + 1, np.inf)
    prev[0] = 0
    action = np.zeros((h, total + 1), np.int32)
    for i, row in enumerate(cost):
        current = np.full_like(prev, np.inf)
        for rank in range(lower, n):
            alt = prev[: total + 1 - rank] + row[rank]
            better = alt < current[rank:]
            action[i, rank:][better] = rank
            current[rank:] = np.minimum(current[rank:], alt)
        prev = current
    result = np.empty(h, np.int32)
    for i in range(h - 1, -1, -1):
        result[i] = action[i, total]
        total -= result[i]
    return result


def fit(data, calibration, destination, core=0, compact=False, pivots=1):
    model = RWKV7(
        data / "RWKV7-G1n-1.5B-20261212", lambda _: matrix(32, 64, 64, budget=524288)
    )
    with np.load(calibration) as stats:
        C = stats["full"]
        frames = stats["heads"] if core else None
    cap = min(48, 64 - core)
    grid = np.array([4, 8, 12, 16, 20, 24, 32, 40, 48])
    if core:
        grid = np.unique(np.r_[1, 2, grid[grid <= cap], cap])
    bits = 8
    base = core * row_bytes(64, bits) + 4
    unit = row_bytes(64, bits) + row_bytes(64 - core, bits)
    loss = np.zeros((model.layers, model.h, len(grid)))

    def normalize(y):
        return (y - y.mean(-1, keepdim=True)) * torch.rsqrt(
            y.var(-1, correction=0, keepdim=True) + model.config["group_norm_epsilon"]
        )

    def measure(i, args, y, gate):
        w = model.weights
        name = f"model.layers.{i}.linear_attn."
        gain = w[name + "g_norm.weight"].float().view(32, 64)
        norm = w[name + "o_proj.weight"].float().square().sum(0).view(32, 64)
        scale = (gate * gain).square() * norm
        inputs = [a.contiguous().numpy() for a in args]
        target = normalize(y)
        for j, r in enumerate(grid):
            options = {
                "budget": int(32 * (base + r * unit)),
                "bits": bits,
                "policy": "fixed",
                "metric": C[i],
                "cap": cap,
                "pivots": pivots,
            }
            if core:
                state = subspace(frames[i], 64, core, compact=compact, **options)
            else:
                state = memory(32, 64, 64, **options)
            read = torch.from_numpy(state.affine(*inputs))
            loss[i, :, j] += (
                ((normalize(read) - target).square() * scale).mean((0, 2)).numpy()
            )

    model.observe = measure
    for idx, ids in streams(
        data, "train", model.tokenizer.encode, 384, count=6, offset=15
    ):
        model.reset()
        model.hidden(ids)
        print("measured", idx, flush=True)
    cost = np.array(
        [[np.interp(np.arange(cap + 1), grid, row) for row in layer] for layer in loss]
    )
    quotas = {}
    for budget in [1152, 2304, 4352]:
        total = 32 * (budget - base) // unit
        lower = max(1 if core else 4, total // 64)
        if total < lower * 32 or total > cap * 32:
            continue
        key = f"{budget}_{core}" if core else str(budget)
        quotas[key] = np.stack([optimal_quotas(table, total, lower) for table in cost])
    np.savez(destination, **quotas, loss=loss, grid=grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--core", type=int, default=0, choices=[0, 8, 16, 24, 32])
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--pivots", type=int, default=1, choices=range(1, 17))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit(args.data, args.calibration, args.out, args.core, args.compact, args.pivots)
