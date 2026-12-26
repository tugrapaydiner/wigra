"""Isolate the order of the second projection in the RWKV replica."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .carry import LAYERS, METHODS, energy

ENGINES = ("numpy", "numpy_ordered")
DISCOVERY = 12
TOTAL = 24
STEPS = 512


def units():
    return list(map(int, np.random.default_rng(38172).permutation(100)[:TOTAL]))


def replay(cell, inputs, native, ranks):
    """Use fixed native inputs and retain the replica's complete history."""
    peak = {"max_gain": -1.0}
    changed = expansions = 0
    read_error = read_energy = 0.0

    def measure(u, tail, coeff, residual):
        nonlocal expansions
        # U may have lost orthogonality. Check the decomposition itself.
        restored = (coeff[:, None, :] @ u)[:, 0] + residual
        norm = np.linalg.norm(tail, axis=1)
        error = np.linalg.norm(restored - tail, axis=1)
        if not np.all(error <= 1e-10 * norm):
            raise ArithmeticError("inconsistent decomposition")
        gain = np.linalg.norm(residual, axis=1) / np.where(norm > 0, norm, 1.0)
        if not np.isfinite(gain).all():
            raise ArithmeticError("nonfinite residual")
        expansions += int((gain > 1 + 1e-10).sum())
        head = int(gain.argmax())
        if gain[head] > peak["max_gain"]:
            axes = u[head, : cell.count[head]]
            eigen = np.linalg.eigvalsh(axes @ axes.T)
            peak.update(
                max_gain=float(gain[head]),
                step=step,
                head=head,
                rank=len(axes),
                lambda_max=float(eigen[-1]) if len(eigen) else 0.0,
            )

    for step, row in enumerate(zip(*inputs, native, ranks, strict=True)):
        *x, observed, count = row
        read = cell.step(*(z.astype(float) for z in x), observe=measure)
        changed += int(np.count_nonzero(cell.count + cell.c != count))
        read_error += energy(read - observed)
        read_energy += energy(observed.astype(float))
    return dict(
        read_energy=read_energy,
        read_error=read_error,
        changed=changed,
        expansions=expansions,
        **peak,
    )


def compare_layers(model, ids, native, replicas):
    from .recurrent import score

    model.set_memory(native)
    rows = []

    def observe(layer, args, y, gate):
        if layer not in LAYERS:
            return
        cell = native(layer)
        if cell.uses_gate:
            args = (*args, gate)
        x = [v.contiguous().numpy() for v in args]
        apply = cell.conditioned if cell.uses_gate else cell.affine
        read, ranks, _ = apply(*x, trace=True)
        if not np.array_equal(y.numpy(), read):
            raise ArithmeticError("native trajectory changed on replay")
        for engine, make in replicas.items():
            rows.append(
                dict(layer=layer, engine=engine, **replay(make(layer), x, read, ranks))
            )

    model.observe = observe
    try:
        reference = score(model, ids)
    finally:
        model.observe = None
    if len(rows) != len(LAYERS) * len(ENGINES):
        raise ArithmeticError("incomplete layer capture")
    return [{**r, **reference} for r in rows]


def measure(data, dest, language):
    import torch

    from wigra.rwkv import RWKV7

    from .assets import RWKV
    from .corpus import books
    from .recurrent import calibration, factory, score

    torch.set_num_threads(2)
    stats, quota = calibration(data, METHODS, True)
    model = RWKV7(data / RWKV, factory("dense", 0, None))
    size = DISCOVERY if language else TOTAL
    docs = books(data, model.tokenizer.encode, STEPS + 1, count=size)
    if [i for i, _ in docs] != units()[:size]:
        raise ValueError("different PG-19 sample")
    writer = None
    with torch.inference_mode(), dest.open("x", newline="") as f:
        for unit, ids in docs:
            for method in METHODS:
                replicas = {
                    e: factory(method, 2304, stats, quota, e, True) for e in ENGINES
                }
                if language:
                    model.set_memory(replicas["numpy_ordered"])
                    observed = score(model, ids)
                    size_bytes = sum(cell.peak for cell in model.memory)
                    rows = [dict(engine="numpy_ordered", state=size_bytes, **observed)]
                else:
                    native = factory(method, 2304, stats, quota, "native", True)
                    rows = compare_layers(model, ids, native, replicas)
                for record in rows:
                    row = dict(article=unit, method=method, **record)
                    if writer is None:
                        writer = csv.DictWriter(f, list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
                print(unit, method, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--language",
        action="store_true",
        help="run the ordered model end to end on the original twelve books",
    )
    args = p.parse_args()
    measure(args.data, args.output, args.language)
