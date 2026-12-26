"""Randomized, warmed single-stream latency. Report one row per timed block."""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns as ns

import numpy as np
import torch

from wigra.rwkv import RWKV7

from . import streams
from .assets import BOLT, RWKV
from .corpus import streams as articles
from .recurrent import calibration, factory


def sets(args):
    """Cycle the methods in an independent random order each round."""
    rng = np.random.default_rng(args.seed)
    for i in range(-1, args.rounds):
        for name in rng.permutation(args.methods):
            yield i, name


def timed(fn, steps):
    elapsed = []
    for j in range(steps):
        start = ns()
        fn(j)
        elapsed.append(ns() - start)
    return elapsed


def native_stats(cells, extra=0, workspace=None):
    return (
        sum(m.state_bytes for m in cells) + extra,
        sum(m.workspace_bytes for m in cells) if workspace is None else workspace,
        sum(m.config_bytes for m in cells),
    )


def stream(args):
    trial = streams.generate(
        args.case, args.seed, length=args.length, heads=8, width=64
    )
    values = trial.inputs(0.985, 1)
    steps = args.steps
    if steps + 64 > args.length:
        raise ValueError("stream requires at least 64 warm-up tokens")
    pre = [v[:-steps] for v in values]
    singles = [
        [v[i : i + 1] for v in values] for i in range(args.length - steps, args.length)
    ]
    for i, name in sets(args):
        base = name.removeprefix("paired_")
        m = streams.build(base, args.budget, 8, 64)
        if name != base:
            m.paired_unpack(True)
            if i < 0:
                ref = streams.build(base, args.budget, 8, 64)
                actual = m.run(*values, trace=True)
                expected = ref.run(*values, trace=True)
                if native_stats([m]) != native_stats([ref]) or any(
                    not np.array_equal(x, y)
                    for x, y in zip(actual, expected, strict=True)
                ):
                    raise ArithmeticError("different unpacking trajectories")
                m.reset()
        start = ns()
        m.run(*pre)
        prefill = ns() - start
        lat = timed(lambda j, cell=m: cell.run(*singles[j]), steps)
        start = ns()
        m.reset()
        m.run(*values)
        batch = ns() - start
        yield i, name, prefill, 0, batch, native_stats([m]), lat


def recurrent(args):
    table, quotas = calibration(args.data, args.methods, args.compact)
    model = RWKV7(args.data / RWKV, factory("dense", 0, None))
    _, ids = articles(
        args.data, "train", model.tokenizer.encode, args.length + args.steps, count=1
    )[0]
    tokens = torch.tensor(ids)
    prefix = tokens[: args.length]
    singles = [tokens[n : n + 1] for n in range(len(prefix), len(tokens))]
    if args.mode == "affine":
        # Replay exactly the same dense-model inputs through all 24 layers.
        frozen = []

        def capture(i, inputs, readout, gate):
            frozen.append([x.contiguous().numpy() for x in (*inputs, gate)])

        model.observe = capture
        model.hidden(tokens)
        model.observe = None
        pre = [[x[: args.length] for x in inputs] for inputs in frozen]
        one = [
            [[x[n : n + 1] for x in inputs] for inputs in frozen]
            for n in range(len(prefix), len(tokens))
        ]

        def run(batch):
            for cell, features in zip(model.memory, batch, strict=True):
                if getattr(cell, "uses_gate", False):
                    cell.conditioned(*features)
                else:
                    cell.affine(*features[:-1])

        def step(j):
            run(one[j])
    else:

        def step(j):
            model.logits(model.hidden(singles[j]))

    for i, name in sets(args):
        model.set_memory(
            factory(name, args.budget, table, quotas, compact=args.compact)
        )
        start = ns()
        if args.mode == "affine":
            run(pre)
        else:
            model.hidden(prefix)
        prefill = ns() - start
        lat = timed(step, args.steps)
        batch = None
        if args.mode == "affine":
            model.reset()
            start = ns()
            run(frozen)
            batch = ns() - start
        memory = native_stats(
            model.memory,
            0 if args.mode == "affine" else model.shift.nbytes,
            model.workspace_bytes,
        )
        yield i, name, prefill, 0, batch, memory, lat


def bolt(args):
    from wigra.bolt import SOURCES, Cursor, load, prefill
    from wigra.bolt import logits as output

    from .bolt_eval import compress_method, parameters
    from .footprint import static_bytes
    from .tasks import wiki

    model, tok = load(args.data / BOLT)
    sample = next(wiki(args.data, tok, "train", args.length, 1, args.steps))
    singles = [torch.tensor([[x]]) for x in sample.suffixes[0]]
    budget = int(3 * 2 * args.length * 512 * args.bits / 8)
    tf, svd = parameters(args, budget)
    last = None
    for i, name in sets(args):
        if i != last:
            start = ns()
            prompt, q = prefill(model, sample.prefix, args.obs)
            prefill_ns = ns() - start
            last = i
        start = ns()
        packed = compress_method(name, prompt, q, budget, tf, svd)
        encode = ns() - start
        cursor = Cursor(packed, args.steps)

        def step(j, ptr=cursor):
            output(model, ptr.hidden(model, singles[j]))

        def read(j, kv=packed.global_kv):
            for layer in SOURCES:
                kv.read(layer)

        if args.mode == "codec" and packed.direct:
            raise ValueError("direct attention does not reconstruct a prefix")
        lat = timed(step if args.mode == "bolt" else read, args.steps)
        state = cursor.nbytes if args.mode == "bolt" else packed.global_kv.nbytes
        static = static_bytes(name, tf, svd, args.length)
        yield i, name, prefill_ns, encode, None, (state, None, static), lat


@torch.inference_mode()
def measure(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.steps < 1 or args.rounds < 1 or len(set(args.methods)) != len(args.methods):
        raise ValueError("positive trial counts and unique methods required")
    experiment = {
        "stream": stream,
        "affine": recurrent,
        "rwkv": recurrent,
        "bolt": bolt,
        "codec": bolt,
    }[args.mode]
    with args.out.open("x", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        fields = [
            "mode",
            "threads",
            "length",
            "budget",
            "trial",
            "method",
            "prefill_ns",
            "encode_ns",
            "batch_ns",
            "state",
            "workspace",
            "static",
            "step_ns",
        ]
        wr.writerow(fields)
        cap = args.bits if args.mode in ("bolt", "codec") else args.budget
        for i, name, pre, enc, batch, usage, lat in experiment(args):
            if i < 0:
                continue
            wr.writerow(
                [
                    args.mode,
                    args.threads,
                    args.length,
                    cap,
                    i,
                    name,
                    pre,
                    enc,
                    batch,
                    *usage,
                    "/".join(map(str, lat)),
                ]
            )
            f.flush()
            print(args.mode, i, name, round(float(np.median(lat)) / 1e6, 4), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--mode", required=True, choices=["stream", "affine", "rwkv", "bolt", "codec"]
    )
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--compact", action="store_true")
    p.add_argument("--case", choices=streams.CASES, default="random")
    p.add_argument("--bits", type=float, default=3.125)
    p.add_argument("--budget", type=int, default=2304)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--obs", type=int, default=16)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=3851)
    measure(p.parse_args())
