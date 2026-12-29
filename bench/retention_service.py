"""Isolated paired service times and process memory on C4, one request at a time."""

import argparse
import csv
import multiprocessing
import os
import weakref
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from bench import population
from bench.assets import BOLT, RWKV
from bench.corrections import make
from bench.footprint import parameter_bytes, snapshot, static_bytes
from bench.retention_order import (
    COLUMNS,
    REPEATS,
    STEPS,
    THREADS,
    TICKS,
    controls,
    dimensions,
    requests,
)
from bench.retention_rows import read


def fitted_bytes(fit):
    """Logical bytes, counting an ordinary fitted Python float as a double."""
    size = 0
    for field in fit.values():
        for x in field.values():
            if isinstance(x, torch.Tensor):
                size += x.nbytes
            elif isinstance(x, float):
                size += 8
            else:
                raise TypeError("unknown calibration field")
    return size


def tables(encoder, name):
    if name in encoder.plan:
        return encoder.plan[name].config_bytes
    n = encoder.n
    if name == "seal":
        return 1024 + 4 * 127 + 4 * 512
    if encoder.fit is not None:
        return fitted_bytes(encoder.fit) + 1024 + 4 * 127 + 4 * n + 8 * 6
    if encoder.frame is not None:
        scalar = sum(
            8
            for f in encoder.frame.values()
            for x in f.values()
            if isinstance(x, float)
        )
        return static_bytes(name, encoder.frame, None, n) + scalar
    return static_bytes(name, None, None, n)


def steps(run, inputs, start):
    elapsed = []
    tick = start
    for x in inputs:
        z = run(x)
        point = perf_counter_ns()
        elapsed.append(point - tick)
        tick = point
    if not torch.isfinite(z).all() or len(elapsed) != STEPS:
        raise ArithmeticError("invalid continuation")
    return dict(zip(TICKS, elapsed, strict=True)), tick - start


class Recurrent:
    def __init__(self, data, method, task, fit):
        from bench.rwkv_retention import factories
        from wigra.rwkv import RWKV7

        with np.load(fit, allow_pickle=False) as f:
            factory = factories(data, dict(f))[method]
        self.model = RWKV7(data / RWKV, factory)
        self.tok = self.model.tokenizer
        self.length, self.branches = dimensions("rwkv", task)
        self.weights = parameter_bytes(self.model.weights.values())
        self.tables = sum(c.config_bytes for c in self.model.memory)

    def request(self, trial, warmup):
        model = self.model
        suffix = trial.suffixes[0]
        seq = torch.tensor(trial.prefix + suffix, dtype=torch.long)
        prefix = seq[: self.length]
        singles = seq[self.length : self.length + STEPS].split(1)
        if len(prefix) != self.length or len(singles) != STEPS:
            raise ValueError("incomplete recurrent input")

        def step(x):
            return model.logits(model.hidden(x))

        start = perf_counter_ns()
        model.reset()
        pre = perf_counter_ns()
        model.hidden(prefix)
        end = perf_counter_ns()
        times, latency = steps(step, singles, end)
        return dict(
            reset_ns=pre - start,
            prefill_ns=end - pre,
            encoding_ns=0,
            cursor_ns=0,
            service_ns=end - start + latency,
            **times,
            state=sum(c.state_bytes for c in model.memory),
            common=model.shift.nbytes,
            workspace=model.workspace_bytes,
        )


def observations(name, length):
    """Number of live query positions needed at each global attention layer."""
    if name in ("balanced", "locked", "pooled", "constant", "unscaled"):
        return 8
    if name == "shapequota":
        return 14 if length == 1024 else 15
    return 16 if name == "guarded" else 0


def collect(model, ids, name):
    """Omit query hooks on controls that do not consume prefix queries."""
    from wigra.bolt import SOURCES, WINDOW, DenseKV, Prefix, prefill

    n = observations(name, len(ids))
    if n:
        dense, query = prefill(model, ids, n)
        return dense, query, {}

    # The two rotary pair encoders need normalized keys before RoPE.
    capture = name in ("pairs", "pairs3")
    keys = {}
    hooks = []
    try:
        if capture:
            for source in SOURCES:
                layer = model.model.layers[source].self_attn

                def record(module, inputs, y, i=source):
                    if y.shape != (1, len(ids), 1, 512) or i in keys:
                        raise ArithmeticError("invalid pre-rotation keys")
                    keys[i] = y[0, :, 0].clone()

                hooks.append(layer.k_norm.register_forward_hook(record))
        output = model.model(input_ids=ids[None], use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    local = {}
    pairs = {}
    for i, layer in enumerate(output.past_key_values.layers):
        if layer.is_initialized:
            pair = torch.stack((layer.keys[0, 0], layer.values[0, 0]))
            if i in SOURCES:
                pairs[i] = pair
            else:
                local[i] = pair[:, -(WINDOW - 1) :].contiguous()
    if (
        len(local) != 12
        or tuple(pairs) != SOURCES
        or (capture and tuple(keys) != SOURCES)
    ):
        raise ArithmeticError("incomplete prefix")
    return Prefix(len(ids), local, DenseKV(pairs)), {}, keys


class Attention:
    def __init__(self, data, method, task, fit):
        from bench.bolt_retention import Encoders
        from wigra.bolt import load

        self.method = method
        self.length, self.branches = dimensions("bolt", task)
        self.model, self.tok = load(data / BOLT)
        self.weights = parameter_bytes(self.model.parameters())
        self.encoder = Encoders(data, self.length, [method])
        self.tables = tables(self.encoder, method)

    def request(self, trial, warmup):
        from wigra.bolt import Cursor, logits

        name = self.method
        ids = torch.tensor(trial.prefix, dtype=torch.long)
        singles = torch.tensor(
            [s[:STEPS] for s in trial.suffixes], dtype=torch.long
        ).split(1, dim=1)
        if (
            len(ids) != self.length
            or len(singles) != STEPS
            or len(singles[0]) != self.branches
        ):
            raise ValueError("incomplete global prefix input")

        def step(x):
            return logits(self.model, cursor.hidden(self.model, x))

        start = perf_counter_ns()
        dense, q, keys = collect(self.model, ids, name)
        pre = perf_counter_ns()
        if warmup and name != "dense":
            refs = [
                weakref.ref(t)
                for group in (dense.global_kv.pairs, q, keys)
                for t in group.values()
            ]
        compressed, _, _ = self.encoder.encode(name, self.model, dense, q, keys)
        del dense, q, keys
        encoded = perf_counter_ns()
        cursor = Cursor(compressed, STEPS, self.branches)
        end = perf_counter_ns()
        times, latency = steps(step, singles, end)
        if cursor.seen != STEPS:
            raise ArithmeticError("wrong number of incremental decodes")
        if warmup and name != "dense" and any(r() is not None for r in refs):
            raise ArithmeticError("uncompressed prefix or observations retained")
        self.carried = cursor
        state = compressed.global_kv.nbytes
        return dict(
            reset_ns=0,
            prefill_ns=pre - start,
            encoding_ns=encoded - pre,
            cursor_ns=end - encoded,
            service_ns=end - start + latency,
            **times,
            state=state,
            common=cursor.nbytes - state,
            workspace=0,
        )


def initialize(model, data, method, task, fit):
    """One fresh interpreter and one method per worker. No simultaneous requests."""
    global engine, examples, ready
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    arrays = population.load(data, data / "population.npz")
    engine = (Recurrent if model == "rwkv" else Attention)(data, method, task, fit)
    examples = [make(arrays, model, engine.tok, task, i) for i in range(REPEATS + 1)]
    del arrays
    ready, _ = snapshot()


@torch.inference_mode()
def measure(index):
    trial = examples[index]
    result = engine.request(trial, index == REPEATS)
    carried, _ = snapshot()
    if isinstance(engine, Attention):
        del engine.carried
    final, peak = snapshot()
    return dict(
        **result,
        unit=trial.unit,
        threads=torch.get_num_threads(),
        prefix=engine.length,
        branches=engine.branches,
        tables=engine.tables,
        weights=engine.weights[0],
        weight_storage=engine.weights[1],
        initial_rss=ready,
        carried_rss=carried,
        final_rss=final,
        peak_rss=peak,
    )


def run(plan, task, data, fit, names, path):
    order = list(requests(plan, task, names))
    with ExitStack() as stack:
        f = stack.enter_context(path.open("x", newline=""))
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        workers = {}
        for name in sorted({n for _, _, n in order}):
            executor = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=initialize,
                    initargs=(plan.model, data, name, task, fit),
                )
            )
            workers[name] = executor
            executor.submit(measure, REPEATS).result()
            print("ready", name, flush=True)
        for i, j, name in order:
            row = workers[name].submit(measure, i).result()
            writer.writerow(
                dict(model=plan.model, task=task, index=i, order=j, method=name, **row)
            )
            f.flush()
            print(plan.model, task, i, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", choices=("rwkv", "bolt"))
    parser.add_argument("task", choices=("text", "records"))
    parser.add_argument("out", type=Path)
    parser.add_argument("scores", nargs="+", type=Path)
    parser.add_argument("--fit", type=Path)
    args = parser.parse_args()
    if args.model == "rwkv":
        from bench.rwkv_retention import PLAN

        if args.fit is None:
            parser.error("provide --fit for RWKV")
    else:
        from bench.bolt_retention import PLAN

        if args.fit is not None:
            parser.error("unexpected recurrent calibration")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    records = read(PLAN, args.scores)
    run(
        PLAN,
        args.task,
        args.data,
        args.fit,
        controls(PLAN, args.task, records),
        args.out,
    )
