"""Replay packed RWKV decisions, including all output-projection cross terms."""

import argparse
import csv
from math import frexp, ldexp
from pathlib import Path

import numpy as np
import torch

from bench import center, population
from bench.assets import RWKV
from bench.corrections import make
from bench.coupled_solver import Coupled, additive, lattice
from bench.replica import decode, encode, solve
from bench.ritz_audit import HORIZON, LAYERS, Audit, assess, spectral
from bench.ritz_replica import Replica, _cut
from wigra.rwkv import RWKV7

DOCUMENTS = 8
POSITIONS = (127, 383)


def states(cell, snapshot, limit, rays):
    """Reconstruct the uncut reference and the three packed options separately."""
    x, u, n, _, _, core, _ = snapshot
    a, b = x.copy(), u.copy()
    core = core.transpose(0, 2, 1)
    result = [np.concatenate((core, a.transpose(0, 2, 1) @ b), axis=2)]
    for j in range(3):
        if j:
            use = limit >= j
            if use.any():
                left, right = a[use], b[use]
                other = rays[use, :, 1] if j == 1 else None
                _cut(left, right, rays[use, :, j - 1], n[use] + 1 - j, other)
                a[use], b[use] = left, right
                if other is not None:
                    rays[use, :, 1] = other
        keep = np.arange(x.shape[1]) < n[:, None] - j
        key = np.zeros_like(a)
        val = np.zeros_like(b)
        key[keep] = decode(encode(a[keep]))
        val[keep] = decode(encode(b[keep], unit=True))
        result.append(np.concatenate((core, key.transpose(0, 2, 1) @ val), axis=2))
    return (np.stack(result) @ cell.synthesis) / cell.key[:, :, None]


def deviations(initial, window, eps):
    """Propagate all four states directly without further compression."""
    q, k, v, decay, left, right = window
    state = initial
    result = []
    for j in range(len(q)):
        previous = (state * right[j, :, :, None]).sum(2)
        state = (
            state * decay[j, :, :, None] + left[j, :, :, None] * previous[:, :, None]
        )
        state += k[j, :, :, None] * v[j, :, None, :]
        y = (state * q[j, :, :, None]).sum(2)
        y -= y.mean(-1, keepdims=True)
        y /= np.sqrt((y * y).mean(-1, keepdims=True) + eps)
        result.append(y[1:] - y[0])
    return np.stack(result, axis=2).transpose(1, 0, 2, 3)


def actions(cell, snapshot):
    x, _, n, grow, write, _, after = snapshot
    previous = n - grow
    add = grow & (previous >= cell.floor)
    total = int(np.maximum(n, cell.floor).sum() - cell.slots)
    if total != add.sum():
        raise ArithmeticError("expected full capacity")
    limits = (n > cell.floor).astype(int) + (grow & (previous > cell.floor))
    _, _, cost, vectors = spectral(x, cell.metric, n, limits)
    w = cell.weights * ((cell.quota + 0.5) / (previous + 0.5)) ** 3
    a = w[:, None] * cost
    first = np.where(add, w * write, a[:, 1])
    second = np.full(cell.h, np.inf)
    two = limits > 1
    second[two] = np.maximum(first[two], a[two, 2] - a[two, 1])
    energy = solve(np.maximum(n, cell.floor), first, second, cell.slots, cell.w)
    chosen = n - after
    plans = {
        "chosen": chosen.tolist(),
        "energy": energy.tolist(),
        "frozen": add.astype(int).tolist(),
    }
    return limits, total, plans, vectors


def observe_cut(cell, snapshot, window, gate, gain, output, importance, eps):
    limits, total, plans, rays = actions(cell, snapshot)
    gaps = deviations(states(cell, snapshot, limits, rays), window, eps)
    wrong = np.arange(3) > limits[:, None]
    gaps[wrong] = gaps[:, 0:1].repeat(3, axis=1)[wrong]
    price = ((gaps**2) * importance.transpose(1, 0, 2)[:, None]).mean((2, 3))
    price[wrong] = 0
    g = gate.transpose(1, 0, 2) * gain[:, None, :]
    # Each output block multiplies the entire vector of signed channel errors.
    weighted = (gaps * g[:, None]).reshape(cell.h, 3 * HORIZON, cell.d)
    projected = (weighted @ output).reshape(cell.h, 3, -1)
    gram, unit = lattice(projected)
    unit /= HORIZON * cell.d
    joint = Coupled(gram, limits.tolist(), total)
    for plan in plans.values():
        joint.score(plan)
    # Preserve within-head cancellation but omit interactions between heads.
    single = (projected**2).sum(2) / (HORIZON * cell.d)
    single[wrong] = 0
    diag = np.rint(np.stack((price, single)) / unit)
    if not np.all((diag >= 0) & (diag < 2**60)):
        raise ArithmeticError("invalid price")
    diag = diag.astype(np.int64)
    # Check against the independent backward-query calculation.
    check = assess(cell, snapshot, window, importance, eps)
    best = additive(diag[0], joint.caps, total)
    for name, plan in dict(**plans, hindsight=best).items():
        value = sum(int(diag[0, j, k]) for j, k in enumerate(plan)) * unit
        if abs(value - check[name]) > unit * cell.h + 1e-9 * check[name]:
            raise ArithmeticError("different diagonal read loss")
    return joint, unit, diag, plans


def layer_inputs(model, i, inputs, gate, positions=POSITIONS):
    cell = model.memory[i]
    prefix = f"model.layers.{i}.linear_attn."
    gain = (
        model.weights[prefix + "g_norm.weight"].double().numpy().reshape(cell.h, cell.d)
    )
    output = model.weights[prefix + "o_proj.weight"].double().numpy()
    output = output.reshape(model.width, cell.h, cell.d).transpose(1, 2, 0).copy()
    eps = model.config["group_norm_epsilon"]
    response = gate.square() * center._gain(model, i)
    for pos in positions:
        window = slice(pos + 1, pos + 1 + HORIZON)
        arrays = tuple(a[window].double().numpy() for a in inputs)
        yield (
            pos,
            observe_cut(
                cell,
                cell.snapshots[pos],
                arrays,
                gate[window].double().numpy(),
                gain,
                output,
                response[window].double().numpy(),
                eps,
            ),
        )
    cell.snapshots.clear()


HEADS = 32
WIDTH = HEADS * 2 + 1
META = ("index", "unit", "layer", "position")
PLANS = ("chosen", "energy", "frozen")
CASE = (
    *META,
    "total",
    "limits",
    *PLANS,
    "grid",
    *(f"{label}{i}" for label in "ab" for i in range(HEADS * 3)),
)
GRAM = ("index", "layer", "position", "row", *(f"c{i}" for i in range(WIDTH)))


def digits(plan):
    return "".join(map(str, plan))


def record(writers, index, unit, layer, position, results):
    joint, step, prices, plans = results
    exponent = frexp(step)[1] - 1
    if len(joint.caps) != HEADS or ldexp(1.0, exponent) != step:
        raise ArithmeticError("unexpected head count or grid")
    table, gram = writers
    table.writerow(
        (
            index,
            unit,
            layer,
            position,
            joint.total,
            digits(joint.caps),
            *(digits(plans[k]) for k in PLANS),
            exponent,
            *prices.ravel(),
        )
    )
    for j, row in enumerate(np.tril(joint.g[:-1, :-1])):
        gram.writerow((index, layer, position, j, *row))


def observe(model, writers, index, unit):
    def audit(i, inputs, y, gate):
        if i in LAYERS:
            for pos, result in layer_inputs(model, i, inputs, gate):
                record(writers, index, unit, i, pos, result)

    return audit


@torch.inference_mode()
def run(data, source, dest, start, stop):
    if not 0 <= start < stop <= DOCUMENTS:
        raise ValueError("invalid document range")
    torch.set_num_threads(1)
    arrays = population.load(data, data / "population.npz")
    with np.load(source, allow_pickle=False) as f:
        fit = dict(f)
    if int(fit["core"]) != 4:
        raise ValueError("expected four protected directions")

    def factory(i):
        return (Audit if i in LAYERS else Replica)(fit, i)

    model = RWKV7(data / RWKV, factory)
    with (
        dest.open("x", newline="") as a,
        dest.with_suffix(".gram.csv").open("x", newline="") as b,
    ):
        writers = (
            csv.writer(a, lineterminator="\n"),
            csv.writer(b, lineterminator="\n"),
        )
        writers[0].writerow(CASE)
        writers[1].writerow(GRAM)
        for index in range(start, stop):
            trial = make(arrays, "rwkv", model.tokenizer, "text", index)
            if len(trial.suffixes) != 1:
                raise ValueError("expected one continuation")
            model.set_memory(factory)
            model.observe = observe(model, writers, index, trial.unit)
            try:
                model.hidden(trial.prefix + trial.suffixes[0])
            finally:
                model.observe = None
            a.flush()
            b.flush()
            print("projected", index, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=DOCUMENTS)
    args = parser.parse_args()
    run(args.data, args.fit, args.out, args.start, args.stop)
