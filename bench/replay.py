"""Compare one-action interventions on RWKV-7 checkpoints with common inputs."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from wigra.rwkv import RWKV7

from .assets import RWKV
from .corpus import books, streams
from .forecast import HORIZON
from .recurrent import calibration, factory
from .replica import decode, encode, solve

LAYERS = (3, 11, 19)


def probes(inputs, scale, start):
    """Future read vectors pulled back onto the current state."""
    q, _, _, decay, left, right = inputs
    z = q[start + 1 : start + 1 + HORIZON].copy()
    for t in range(HORIZON - 1, -1, -1):
        i = start + 1 + t
        rows = z[t:]
        rows[:] = rows * decay[i] + right[i] * (left[i] * rows).sum(-1, keepdims=True)
    multiplier = (0.9 ** np.arange(HORIZON))[:, None] * scale[
        start + 1 : start + 1 + HORIZON
    ]
    return (z * np.sqrt(multiplier)[..., None]).transpose(1, 0, 2)


def exact(loss, removals):
    """Best admissible hindsight decision. Packing may break monotonicity."""
    prev = np.full(removals + 1, np.inf)
    prev[0] = 0
    for head in loss:
        step = np.full_like(prev, np.inf)
        for j, cost in enumerate(head):
            if np.isfinite(cost) and j <= removals:
                np.minimum(step[j:], prev[: len(step) - j] + cost, out=step[j:])
        prev = step
    return float(prev[-1])


def losses(snapshot, q, cell, *, unrounded=False):
    """Pre-packing candidate uses the current incoming represented state.

    The error includes INT8 re-encoding unless unrounded is requested.
    Core errors are excluded because all actions use the same fixed core.
    """
    s = snapshot
    x, u = s["x"].copy(), s["u"].copy()
    z, vector = s["z"], s["direction"]
    h = len(x)
    ids = np.arange(h)

    def read(a, b):
        return (q @ a.swapaxes(1, 2)) @ b

    def packed(a, b):
        if unrounded:
            return read(a, b)
        return read(decode(encode(a)), decode(encode(b, unit=True)))

    def loss(candidate):
        return np.square(candidate - target).sum(axis=(1, 2))

    innovation = vector[:, None]
    target = read(x, u) + read(z[:, None], innovation)
    full = packed(x, u) + packed(z[:, None], innovation) * s["grow"][:, None, None]
    rows = ids[s["grow"]]
    index = s["winner"][rows]
    a, b = s["axis"][rows].T[..., None]
    new = a * u[rows, index] + b * vector[rows]
    scale = np.linalg.norm(new, axis=-1, keepdims=True).clip(min=1e-12)
    x[rows, index] = (a * x[rows, index] + b * z[rows]) * scale
    u[rows, index] = new / scale
    reduced = packed(x, u)
    x[ids, s["donate"]] = 0
    donated = packed(x, u)
    first = np.where(s["grow"][:, None, None], reduced, donated)
    action = np.stack((loss(full), loss(first), loss(donated)), axis=1)
    if not unrounded:
        # Confirm that the packet retained by the online algorithm matches the
        # scored action even when the rotation and donation affect the same slot.
        occupied = np.arange(cell.count.max()) < cell.count[:, None]
        a = np.zeros((*occupied.shape, cell.d))
        b = np.zeros((*occupied.shape, cell.m))
        a[occupied], b[occupied] = decode(cell.x), decode(cell.u)
        if not np.allclose(
            loss(read(a, b)), action[ids, s["chosen"]], rtol=1e-7, atol=1e-11
        ):
            raise ArithmeticError("intervention lost the online state")
    remaining = s["count"][:, None] - np.arange(3)
    valid = (remaining >= cell.floor) & (remaining <= cell.maximum)
    valid &= remaining >= s["previous"][:, None] - 1
    return np.where(valid, action, np.inf)


def checkpoints(cell, inputs, gate):
    """Yield after a saturated allocation, before computing any future probes."""
    for t, row in enumerate(zip(*inputs, strict=True)):
        sample = (
            t >= 64
            and t % HORIZON == 0
            and t + HORIZON < len(gate)
            and cell.count.sum() == cell.capacity
            and cell.count.min() >= cell.floor
        )
        cell.step(*row, gate[t], capture=sample)
        if sample:
            yield t


def compare(cell, inputs, gate, scale):
    """Replay a fixed dense trajectory with the independent implementation."""
    scores = {
        "decisions": 0,
        "transfers": 0,
        "changed": 0,
        "stay": 0.0,
        "static": 0.0,
        "causal": 0.0,
        "hindsight": 0.0,
    }
    for t in checkpoints(cell, inputs, gate):
        s = cell.last
        loss = losses(s, probes(inputs, scale, t), cell)
        base = s["base"]
        if cell.anchor:
            base *= (cell.fixed + 0.5) / (s["previous"] + 0.5)
        static = solve(s["count"], *base, cell.capacity, cell.maximum)
        choices = {
            "stay": s["grow"].astype(int),
            "static": static,
            "causal": s["chosen"],
        }
        lower = exact(loss, int(s["count"].sum() - cell.capacity))
        if not np.isfinite(lower):
            raise ArithmeticError("no feasible decision")
        scores["hindsight"] += lower
        for name, decision in choices.items():
            total = float(loss[np.arange(cell.h), decision].sum())
            if not np.isfinite(total) or total < lower - 1e-9:
                raise ArithmeticError("invalid hindsight bound")
            scores[name] += total
        scores["decisions"] += 1
        scores["transfers"] += int((cell.count - s["previous"]).clip(min=0).sum())
        scores["changed"] += int((static != s["chosen"]).any())
    if not scores["decisions"]:
        raise ArithmeticError("pool never saturated")
    return scores


@torch.inference_mode()
def evaluate(args, analysis=compare):
    torch.set_num_threads(args.threads)
    stats, quotas = calibration(args.data, [args.method], True)
    make = factory(args.method, args.budget, stats, quotas, "numpy", True)
    model = RWKV7(args.data / RWKV, factory("dense", 0, None))
    if args.split == "pg":
        docs = books(args.data, model.tokenizer.encode, 512, args.count)
    else:
        docs = streams(args.data, args.split, model.tokenizer.encode, 512, args.count)

    def observe(i, inputs, y, gate):
        if i not in LAYERS:
            return
        gain = torch.from_numpy(stats["gain"][i])
        weight = (gate.square() * gain).mean(-1) / (
            y.var(-1, correction=0) + float(stats["eps"])
        )
        result = analysis(
            make(i),
            [a.double().numpy() for a in inputs],
            gate.double().numpy(),
            weight.double().numpy(),
        )
        results[i] = result

    model.observe = observe
    with args.out.open("x", newline="") as out:
        writer = None
        for idx, ids in docs:
            results = {}
            model.reset()
            model.hidden(ids)
            for i in LAYERS:
                row = {
                    "split": args.split,
                    "article": idx,
                    "layer": i,
                    "method": args.method,
                    "budget": args.budget,
                    **results[i],
                }
                if writer is None:
                    writer = csv.DictWriter(out, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            out.flush()
            print(args.split, idx, flush=True)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--split", choices=["train", "validation", "test", "pg"], default="validation"
    )
    parser.add_argument(
        "--method", choices=["causal8", "causal16", "causal24"], default="causal16"
    )
    parser.add_argument("--budget", type=int, default=2304)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--count", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(arguments())
