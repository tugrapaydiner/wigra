"""Fit a centered recurrent basis, a fixed-rank control and transfer prices."""

import argparse
from pathlib import Path

import numpy as np
import torch

from wigra import matrix
from wigra.rwkv import RWKV7
from wigra_affine import (
    CenteredMemory,
    RitzMemory,
    centered_basis,
    key_scale,
    value_scale,
)

from .assets import RWKV
from .corpus import streams
from .quota import optimal_quotas

GRID = np.array([1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 40, 47, 51, 55, 59])
BUDGET = 32 * 2304
PRODUCTS = 32 * 65536
PIVOTS = {4: 10, 8: 11, 12: 12, 16: 12, 20: 14, 24: 16}


def layout(core):
    if core not in PIVOTS:
        raise ValueError("unsupported protected rank")
    grid = np.unique(np.minimum(GRID, 63 - core))
    slots = (BUDGET - 32 * (4 + 68 * core)) // (135 - core)
    return grid, slots, max(1, slots // 64)


def _gain(model, layer):
    prefix = f"model.layers.{layer}.linear_attn."
    scale = model.weights[prefix + "g_norm.weight"].float().square()
    proj = model.weights[prefix + "o_proj.weight"].float().square().sum(0)
    return (scale * proj).view(model.h, model.d)


def _run(model, data, offset, observe):
    model.observe = observe
    for unit, ids in streams(
        data, "train", model.tokenizer.encode, 384, count=6, offset=offset
    ):
        model.reset()
        model.hidden(ids)
        print("calibrated", unit, flush=True)
    model.observe = None


def _basis(data, model, gain):
    shape = model.layers, model.h, model.d
    moment = torch.zeros((*shape, model.d), dtype=torch.float64)
    response = torch.zeros(shape, dtype=torch.float64)

    def observe(i, inputs, y, gate):
        x = inputs[2].double().transpose(0, 1)
        moment[i] += x.mT @ x
        response[i] += (gate.square() * gain[i]).sum(0)

    _run(model, data, 32, observe)
    scale = value_scale(response.numpy())
    return scale, centered_basis(moment.numpy(), scale)


def _profiles(model, data, gain, transforms, core):
    grid, _, _ = layout(core)
    # Calibration measurements use each rank in isolation, without the
    # deployment pool. The final quota solve restores both budget limits.
    shape = model.layers, model.h, len(grid)
    costs, prices = np.zeros(shape), np.zeros(shape)
    eps = model.config["group_norm_epsilon"]

    def normalize(y):
        s = y.var(-1, correction=0, keepdim=True)
        return (y - y.mean(-1, keepdim=True)) * torch.rsqrt(s + eps)

    def observe(i, inputs, y, gate):
        target = normalize(y)
        response = gate.square() * gain[i]
        arrays = [a.contiguous().numpy() for a in inputs]
        for j, rank in enumerate(grid):
            cell = CenteredMemory(
                transforms["basis"][i],
                core,
                transforms["key"][i],
                transforms["metric"][i],
                transforms["value"][i],
                budget=model.h * (4 + 68 * core + (135 - core) * int(rank)),
                max_products=model.h * 250000,
                fixed=True,
                pivots=PIVOTS[core],
            )
            actual, _, loss = cell.affine(*arrays, trace=True)
            delta = (normalize(torch.from_numpy(actual)) - target).square()
            costs[i, :, j] += (delta * response).mean((0, 2)).numpy()
            prices[i, :, j] += loss[48:].mean(0)

    _run(model, data, 15, observe)
    return costs / 6, prices / 6


def _quota(costs, prices, core):
    grid, slots, minimum = layout(core)

    def interpolate(rows):
        return np.array(
            [
                [np.interp(np.arange(64 - core), grid, row) for row in layer]
                for layer in rows
            ]
        )

    table = interpolate(costs)
    quotas = np.array([optimal_quotas(row, slots, minimum) for row in table])
    if np.any(quotas.sum(1) != slots):
        raise ArithmeticError("inconsistent calibration")

    def at(a, shift=0):
        rank = (quotas + shift).clip(1, 63 - core)
        return np.take_along_axis(a, rank[..., None], axis=-1)[..., 0]

    risk = at(table)
    slope = (at(table, -3) - at(table, 3)).clip(min=0) + 0.01 * risk
    return {
        "quotas": quotas,
        "price": at(interpolate(prices)),
        "risk": risk,
        "slope": slope,
    }


def relative(x):
    """Clip multiplicative deviations from a layer's median log price."""
    y = np.log(np.maximum(x, 1e-35))
    value = np.exp((y - np.median(y, axis=-1, keepdims=True)).clip(-4.5, 4.5))
    return value.astype(np.float32)


def factory(stats, policy="calibrated", *, ritz=False):
    """Create a layer constructor for RWKV7.set_memory, given a loaded fit."""
    core = int(stats["core"])
    _, slots, minimum = layout(core)
    fixed = policy in ("fixed", "equal", "rebase", "graph")
    options = ("fixed", "equal", "calibrated", "raw", "isotropic")
    if policy not in options + (("energy", "graph") if ritz else ("rebase",)):
        raise ValueError("unexpected transfer policy")
    weight = np.sqrt(relative(stats["slope"]) / relative(stats["price"]))

    def make(i):
        quotas = stats["quotas"][i]
        if policy == "equal":
            quotas = np.full(32, slots // 32) + (np.arange(32) < slots % 32)
        cell_type = RitzMemory if ritz else CenteredMemory
        params = (
            {"energy": policy == "energy", "graph": policy == "graph"}
            if ritz
            else {
                "pivots": 1 if policy == "rebase" else PIVOTS[core],
                "rebase": policy == "rebase",
            }
        )
        cell = cell_type(
            stats["basis"][i],
            core,
            stats["key"][i],
            np.ones((32, 64)) if policy == "isotropic" else stats["metric"][i],
            stats["value"][i],
            budget=BUDGET,
            max_products=PRODUCTS,
            floor=minimum,
            fixed=fixed,
            quotas=quotas,
            anchor=0 if fixed else 3,
            weights=weight[i]
            if policy in ("calibrated", "isotropic", "energy")
            else (),
            **params,
        )
        if cell.residual_columns != slots:
            raise ArithmeticError("unexpected deployed rank")
        return cell

    return make


@torch.inference_mode()
def fit(data, destination, core=16):
    layout(core)
    model = RWKV7(data / RWKV, lambda _: matrix(32, 64, 64, budget=524288, bits=32))
    if (model.layers, model.h, model.d) != (24, 32, 64):
        raise ValueError("expected the 24-layer RWKV-7 checkpoint")
    gain = [_gain(model, i) for i in range(model.layers)]
    with np.load(data / "calibration.npz") as f:
        metric = f["full"]
    with np.load(data / "energy.npz") as f:
        key = key_scale(f["power"], np.sqrt(metric.astype(np.float64)))
    value, basis = _basis(data, model, gain)
    transforms = {"basis": basis, "key": key, "metric": metric, "value": value}
    costs, prices = _profiles(model, data, gain, transforms, core)
    profiles = _quota(costs, prices, core)
    with destination.open("xb") as out:
        np.savez(out, core=core, **transforms, **profiles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--core", type=int, choices=tuple(PIVOTS), default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit(args.data, args.out, args.core)
