"""Separate same-state errors from accumulated errors in the PG-19 replication."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .replica import decode

METHODS = ("causal16x8", "branch16x8")
LAYERS = (3, 11, 19)
CARRY = ("neither", "core", "residual", "both")


def row(width):
    return np.dtype([("scale", np.float32, (1,)), ("codes", np.uint8, (width,))])


def numbers(a):
    # Each INT8 field is stored with an offset of 127.
    return (a["codes"].astype(np.int16) - 127).astype(np.int8), a["scale"]


def state(cell):
    """Decode active native packets. The caller retains no earlier history."""
    core, counts, tail = cell.state8()
    n = np.frombuffer(counts, dtype=np.intc)
    front = np.frombuffer(core, row(64)).reshape(32, 16)
    pairs = np.frombuffer(tail, np.dtype([("x", row(64)), ("u", row(48))]))
    if (
        len(n) != 32
        or np.any((n < 0) | (n > 48))
        or len(pairs) != n.sum()
        or len(pairs) > 323
    ):
        raise ValueError("invalid packed complement")
    return numbers(front), n, numbers(pairs["x"]), numbers(pairs["u"])


def matrix(n, x, u):
    # Remove the sign and basis ambiguity before comparing states.
    width = int(n.max())
    occupied = np.arange(width) < n[:, None]
    keys = np.zeros((32, width, 64))
    values = np.zeros((32, width, 48))
    keys[occupied] = decode(x)
    values[occupied] = decode(u)
    return keys.transpose(0, 2, 1) @ values


def energy(a):
    return float(np.einsum("i,i", a.ravel(), a.ravel()))


def replay(native, replicas, inputs, observed):
    """All four paths take the same inputs, recorded in the native model."""
    metrics = {
        k: {
            "changed": 0,
            "transfers": 0,
            "unequal_steps": 0,
            "read_error": 0.0,
            "core_error": 0.0,
            "residual_error": 0.0,
        }
        for k in CARRY
    }
    total = {"read_energy": 0.0, "core_energy": 0.0, "residual_energy": 0.0}
    call = native.conditioned if native.uses_gate else native.affine
    for t, entry in enumerate(zip(*inputs, strict=True)):
        one = [x[None] for x in entry]
        y, rank, _ = call(*one, trace=True)
        if not np.array_equal(y[0], observed[t]):
            raise ArithmeticError("different native read on replay")
        core, n, x, u = state(native)
        if not np.array_equal(rank[0], 16 + n):
            raise ArithmeticError("trace and packed counts disagree")
        front, tail = decode(core), matrix(n, x, u)
        read = y[0].astype(float)
        total["read_energy"] += energy(read)
        total["core_energy"] += energy(front)
        total["residual_energy"] += energy(tail)
        entry64 = [v.astype(float) for v in entry]
        for name, cell in replicas.items():
            # Compare the newly committed state *before* resynchronization.
            alternate = cell.step(*entry64)
            r = metrics[name]
            r["changed"] += int(np.count_nonzero(cell.count != n))
            r["unequal_steps"] += int(not np.array_equal(cell.count, n))
            gap = np.abs(n - cell.count).sum()
            if cell.count.sum() != n.sum():
                raise ArithmeticError("different global rank")
            r["transfers"] += int(gap // 2)
            r["read_error"] += energy(alternate - read)
            r["core_error"] += energy(decode(cell.core) - front)
            r["residual_error"] += energy(matrix(cell.count, cell.x, cell.u) - tail)
            if name in ("neither", "residual"):
                cell.core = core
            if name in ("neither", "core"):
                cell.count, cell.x, cell.u = n, x, u
    return [dict(carry=k, **total, **metrics[k]) for k in CARRY]


def inspect(model, unit, ids, name, stats, quota):
    from .recurrent import factory, score

    native = factory(name, 2304, stats, quota, "native", True)
    alternate = factory(name, 2304, stats, quota, "numpy", True)
    model.set_memory(native)
    rows = []

    def observe(layer, args, read, gate):
        if layer not in LAYERS:
            return
        cell = native(layer)
        if cell.uses_gate:
            args = (*args, gate)
        values = [a.contiguous().numpy() for a in args]
        replicas = {k: alternate(layer) for k in CARRY}
        for r in replay(cell, replicas, values, read.numpy()):
            rows.append(dict(article=unit, method=name, layer=layer, **r))

    model.observe = observe
    try:
        outcome = score(model, ids)
    finally:
        model.observe = None
    if len(rows) != len(LAYERS) * len(CARRY):
        raise ArithmeticError("incomplete layer capture")
    for r in rows:
        yield {**r, **outcome}


def measure(data, output):
    import torch

    from wigra.rwkv import RWKV7

    from .assets import RWKV
    from .corpus import books
    from .recurrent import calibration, factory

    torch.set_num_threads(2)
    stats, quota = calibration(data, METHODS, True)
    model = RWKV7(data / RWKV, factory("dense", 0, None))
    documents = books(data, model.tokenizer.encode, 513, count=12)
    writer = None
    with torch.inference_mode(), output.open("x", newline="") as f:
        for unit, ids in documents:
            for name in METHODS:
                for record in inspect(model, unit, ids, name, stats, quota):
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(record), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(record)
                f.flush()
                print(unit, name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    measure(args.data, args.output)
