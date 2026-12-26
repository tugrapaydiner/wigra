"""Causal associative recall under stationary and adversarial writes."""

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wigra import associative, matrix, memory, periodic, row_bytes
from wigra.budget import capacity

from .costs import LIMITS, check, stream_products

CASES = (
    "random",
    "moving",
    "bursts",
    "clustered",
    "overwrite",
    "reversal",
    "orthogonal",
)


@dataclass
class Stream:
    query: np.ndarray
    key: np.ndarray
    value: np.ndarray
    active: np.ndarray
    age: np.ndarray
    answer: np.ndarray
    vocabulary: np.ndarray
    hot: np.ndarray

    def inputs(self, decay, rate):
        alpha = np.where(self.active, decay, 1.0).astype("f")
        beta = self.active.astype("f") * np.float32(rate)
        return self.query, self.key, self.value, alpha, beta


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-12)


def generate(
    case, seed, *, length=512, heads=8, width=64, phase=128, classes=256, noise=0.20
):
    """Each question addresses an earlier write and uses the latest value.

    Only numeric queries, keys, values and gates are supplied to a method.
    The random vocabulary and address indices belong solely to the scorer.
    """
    if (
        case not in CASES
        or phase < 64
        or length % phase
        or heads % 4
        or width < 32
        or not 0 <= noise <= 4
    ):
        raise ValueError("invalid stream configuration")
    rng = np.random.default_rng([seed, CASES.index(case), 8741])

    def vectors(*dims):
        return unit(rng.standard_normal((*dims, width), dtype=np.float32))

    t, h = length, heads
    word = vectors(classes)
    key = vectors(t, h)
    labels = rng.integers(classes, size=(t, h))
    active = np.ones((t, h), bool)
    hot = np.zeros_like(active)
    lookup = np.empty((t, h), np.int32)
    if case in ("random", "clustered", "reversal"):
        if case == "clustered":
            # Unrelated addresses with the same prototype have cosine ~0.8.
            proto = vectors(h, 8)
            key = unit(2 * proto[np.arange(h), rng.integers(8, size=(t, h))] + key)
        for j in range(t):
            lo = max(0, j - 3 * phase // 4)
            hi = j
            if case == "reversal":
                start = j // phase * phase
                # Repeated reads of a few recent records are followed by
                # requests for the earliest quarter while decoys keep arriving.
                lo = max(start, j - 8)
                if j - start >= 3 * phase // 4:
                    lo, hi = start, start + phase // 4
                    hot[j] = True
            lookup[j] = rng.integers(lo, max(lo + 1, hi), size=h)
    else:
        order = rng.permutation(h)
        for start in range(0, t, phase):
            group = (start // phase) % 4
            for i in range(h):
                busy = order[i] % 4 == group
                span = slice(start, start + phase)
                hot[span, i] = busy
                if case in ("moving", "bursts"):
                    # The busy group changes without announcements or resets.
                    n = 5 * phase // 8 if busy else 6
                    if case == "bursts" and not busy:
                        active[span, i] = rng.random(phase) < 0.15
                        active[start, i] = True
                else:
                    n = width if case == "orthogonal" else 32
                addresses = vectors(n)
                if case == "orthogonal":
                    addresses = np.linalg.qr(addresses)[0]
                values = rng.integers(classes, size=n)
                at = np.full(n, -1)
                sequence = rng.permutation(n)
                for offset in range(phase):
                    j = start + offset
                    write = active[j, i]
                    k = sequence[offset % n] if offset < n else rng.integers(n)
                    if write:
                        key[j, i] = addresses[k]
                        if case in ("moving", "bursts"):
                            labels[j, i] = values[k]
                        at[k] = j
                    else:
                        key[j, i] = 0
                    previous = at[(at >= 0) & (at < j)]
                    lookup[j, i] = (
                        previous[rng.integers(len(previous))] if len(previous) else j
                    )
    columns = np.arange(h)
    q = unit(key[lookup, columns] + noise * vectors(t, h))
    v = word[labels].copy()
    v[~active] = 0
    age = np.arange(t)[:, None] - lookup
    return Stream(q, key, v, active, age, labels[lookup, columns], word, hot)


def build(name, budget, heads, width):
    """Construct a state from a byte cap per head."""
    h, d = heads, width
    size = budget * h
    if name == "dense":
        return matrix(h, d, d, budget=h * d * d * 4)
    match = re.fullmatch(r"([a-z]+)(1|2|4|8|16|32)", name)
    if not match:
        raise ValueError(f"invalid method {name}")
    mode, bits = match[1], int(match[2])
    if mode in ("hamming", "sign", "map", "fifo", "sink", "pool", "tova", "heavy"):
        return associative(h, d, d, budget=size, policy=mode, bits=bits)
    if mode in ("gated", "delta", "ia", "hebb"):
        return matrix(h, d, d, budget=size, bits=bits, policy=mode)
    if mode == "pace":
        return periodic(h, d, d, budget=size, bits=bits, group=32)
    policy = {
        "wigra": "wigra",
        "fixed": "fixed",
        "star": "star",
        "matching": "matching",
        "local": "fixed_matching",
        "packet": "packet",
        "capped": "wigra",
        "axis": "no_rotation",
        "write": "write_energy",
        "relative": "wigra",
        "spectral": "spectral",
        "rebase": "rebase",
        "free": "wigra",
    }[mode]
    average = (budget - 4) // (2 * row_bytes(d, bits))
    floor = 1 if mode == "free" else min(48, d, max(1, average // 2))
    if mode == "capped":
        # Match the additional arithmetic paid by packet pricing by
        # keeping its pool size, while using the original plane prices.
        ranks = capacity(h, d, d, LIMITS[budget] * heads, packet=True)
        size = min(size, 4 * h + 2 * ranks * row_bytes(d, bits))
    return memory(
        h,
        d,
        d,
        budget=size,
        bits=bits,
        policy=policy,
        floor=floor,
        cap=min(48, d),
        relative=int(mode == "relative"),
        max_products=LIMITS[budget] * heads
        if budget in LIMITS and mode not in ("spectral", "rebase")
        else None,
    )


def score(stream, out):
    ok = stream.age > 0
    ok[:16] = False
    if not ok.any() or not np.isfinite(out).all():
        raise ArithmeticError("invalid stream result")
    x = out[ok]
    target = stream.answer[ok]
    true = stream.vocabulary[target]
    prediction = (x @ stream.vocabulary.T).argmax(1)
    hit = prediction == target
    far = stream.age[ok] >= 32
    busy = stream.hot[ok]
    return {
        "probes": int(ok.sum()),
        "hits": int(hit.sum()),
        "far": int(far.sum()),
        "far_hits": int(hit[far].sum()),
        "hot": int(busy.sum()),
        "hot_hits": int(hit[busy].sum()),
        "cosine_sum": float((unit(x) * true).sum(dtype=np.float64)),
        "error_sum": float(np.square(x - true).sum(dtype=np.float64)),
    }


def evaluate(args):
    if (
        len(set(args.methods)) != len(args.methods)
        or not 0 < args.rate <= 2
        or not 0 < args.decay <= 1
    ):
        raise ValueError("invalid stream settings")
    order = np.random.default_rng(6581)
    fields = [
        "case",
        "seed",
        "budget",
        "length",
        "noise",
        "phase",
        "heads",
        "width",
        "rate",
        "decay",
        "method",
        "probes",
        "hits",
        "far",
        "far_hits",
        "hot",
        "hot_hits",
        "cosine_sum",
        "error_sum",
        "state",
        "products",
        "workspace",
        "static",
        "active_max",
        "transfers",
    ]
    with args.out.open("x", newline="") as f:
        table = csv.DictWriter(f, fields, lineterminator="\n")
        table.writeheader()
        for seed in range(args.first, args.first + args.count):
            for case in args.cases:
                task = generate(
                    case,
                    seed,
                    length=args.length,
                    heads=args.heads,
                    width=args.width,
                    noise=args.noise,
                    phase=args.phase,
                )
                values = task.inputs(args.decay, args.rate)
                for budget in args.budgets:
                    for name in order.permutation(args.methods):
                        state = build(name, budget, args.heads, args.width)
                        products = check(
                            stream_products(
                                name, budget, args.heads, args.width, state.state_bytes
                            ),
                            budget,
                            args.heads,
                        )
                        ws = state.workspace_bytes
                        out, occupancy, _ = state.run(*values, trace=True)
                        if name != "dense" and state.state_bytes > budget * args.heads:
                            raise ValueError("persistent budget exceeded")
                        if state.workspace_bytes != ws:
                            raise ValueError("unexpected dynamic storage")
                        # Simultaneous decreases and increases measure actual
                        # cross-head movement, excluding initial growth.
                        increments = np.diff(occupancy, axis=0)
                        moves = np.minimum(
                            increments.clip(min=0).sum(1),
                            (-increments).clip(min=0).sum(1),
                        )
                        table.writerow(
                            {
                                "case": case,
                                "seed": seed,
                                "budget": budget,
                                "length": args.length,
                                "noise": args.noise,
                                "phase": args.phase,
                                "heads": args.heads,
                                "width": args.width,
                                "rate": args.rate,
                                "decay": args.decay,
                                "method": name,
                                **score(task, out),
                                "state": state.state_bytes,
                                "products": products,
                                "workspace": ws,
                                "static": state.config_bytes,
                                "active_max": int(occupancy.sum(1).max()),
                                "transfers": int(moves.sum()),
                            }
                        )
                f.flush()
            print("seed", seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--budgets", nargs="+", type=int, default=[2304])
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--noise", type=float, default=0.20)
    p.add_argument("--phase", type=int, default=128)
    p.add_argument("--decay", type=float, default=0.985)
    p.add_argument("--rate", type=float, default=1.0)
    evaluate(p.parse_args())
