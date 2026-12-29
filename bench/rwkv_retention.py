"""Measure bounded recurrent memories on the fixed C4 sample."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from bench import center, population, recurrent
from bench.assets import RWKV
from bench.corrections import make
from bench.costs import recurrent_products
from bench.retention import Teacher, Writer
from bench.retention_stats import Plan
from wigra.rwkv import RWKV7

CORE = 4
CONTROLS = ("pace", "step4", "branch16x8", "adaptive16x8", "causal16x8")
POLICIES = ("graph", "equal", "fixed", "energy", "isotropic", "calibrated")
METHODS = ("dense", *CONTROLS, "planes", *POLICIES)
REPLICATION = ("dense", "fixed", "calibrated")
REPLICATE = {"text": 16, "records": 16}
PLAN = Plan(
    "rwkv",
    "calibrated",
    (*CONTROLS, "planes"),
    ("graph", "equal", "fixed"),
    ("energy", "isotropic"),
)


class Recording:
    """Summarize alternatives only after the independent layer has run."""

    def __init__(self, stream):
        self.writer = None
        self.stream = stream

    def record(self, model, index, unit):
        from bench.ritz_audit import Audit

        def observe(i, inputs, y, gate):
            cell = model.memory[i]
            if not isinstance(cell, Audit):
                return
            response = gate.square() * center._gain(model, i)
            stream = [a.numpy() for a in inputs]
            eps = model.config["group_norm_epsilon"]
            for position, result in cell.analyze(stream, response.numpy(), eps):
                row = {
                    "index": index,
                    "unit": unit,
                    "layer": i,
                    "position": position,
                    **result,
                }
                if self.writer is None:
                    self.writer = csv.DictWriter(
                        self.stream, fieldnames=list(row), lineterminator="\n"
                    )
                    self.writer.writeheader()
                self.writer.writerow(row)
            self.stream.flush()

        return observe


def factories(data, fit, *, replica=False, audit=False):
    if int(fit["core"]) != CORE:
        raise ValueError("unexpected number of protected directions")
    options = {"dense": recurrent.factory("dense", 2304, None)}
    if replica:
        from bench.ritz_audit import LAYERS, Audit
        from bench.ritz_replica import Replica

        options["fixed"] = lambda i: Replica(fit, i, "fixed")
        options["calibrated"] = lambda i: (Audit if audit and i in LAYERS else Replica)(
            fit, i
        )
        return options

    stats, quotas = recurrent.calibration(data, CONTROLS, compact=True)
    for name in CONTROLS:
        options[name] = recurrent.factory(name, 2304, stats, quotas, compact=True)
    options["planes"] = center.factory(fit)
    for policy in POLICIES:
        options[policy] = center.factory(fit, policy, ritz=True)
    return options


def resources(model, name, *, replica=False):
    """Count persistent memory for this stream and bound the most costly layer."""
    cells = model.memory
    if name == "dense":
        return sum(c.state_bytes for c in cells), model.shift.nbytes, 0
    if replica:
        # The verification engine has a variable-length packed list and
        # unrestricted NumPy scratch. It is excluded from deployment timing.
        sizes = [c.peak for c in cells]
        products = 0
    else:
        sizes = [c.state_bytes for c in cells]
        if name in CONTROLS:
            products = recurrent_products(name, 2304, True)
        else:
            products = max(c.products for c in cells)
        if products is None or not 0 < products <= center.PRODUCTS:
            raise ArithmeticError("layer exceeds product budget")
    if max(sizes) > center.BUDGET:
        raise ArithmeticError("layer exceeds state budget")
    return sum(sizes), model.shift.nbytes, products


def blocks(model, trial):
    if len(trial.suffixes) != 1:
        raise ValueError("expected a single teacher-forced stream")
    suffix = trial.suffixes[0]
    # Probe positions index the suffix, whose first state follows prefill.
    hidden = model.hidden(trial.prefix + suffix)[len(trial.prefix) :]
    if trial.positions:
        if (
            len(trial.positions) != len(trial.targets)
            or trial.positions != sorted(set(trial.positions))
            or trial.positions[0] < 0
            or trial.positions[-1] != len(suffix) - 1
            or any(
                suffix[pos + 1] != y
                for pos, y in zip(trial.positions[:-1], trial.targets[:-1], strict=True)
            )
        ):
            raise ValueError("misaligned autoregressive probes")
        hidden = hidden[trial.positions]
    for chunk in hidden.split(64):
        yield model.logits(chunk)


@torch.inference_mode()
def measure(model, options, writer, index, trial, *, replica=False, recording=None):
    teacher = Teacher(trial)
    for name, factory in options.items():
        model.set_memory(factory)
        if recording is not None and name == "calibrated":
            model.observe = recording.record(model, index, trial.unit)
        try:
            score = teacher.evaluate(blocks(model, trial), dense=name == "dense")
        finally:
            model.observe = None
        usage = resources(model, name, replica=replica)
        writer.add(index, trial.unit, name, *usage, score)


def run(data, fit, task, start, stop, out, *, replica=False):
    limit = REPLICATE[task] if replica else population.SIZES[task]
    if not 0 <= start < stop <= limit:
        raise ValueError("invalid sample range")
    audit = replica and task == "text"
    arrays = population.load(data, data / "population.npz")
    with np.load(fit, allow_pickle=False) as source:
        options = factories(data, dict(source), replica=replica, audit=audit)
    model = RWKV7(data / RWKV, options["dense"])
    from contextlib import ExitStack

    with ExitStack() as files:
        recording = None
        stream = files.enter_context(out.open("x", newline=""))
        if audit:
            file = out.with_suffix(".cuts.csv")
            recording = Recording(files.enter_context(file.open("x", newline="")))
        writer = Writer(stream, "rwkv", task)
        for i in range(start, stop):
            trial = make(arrays, "rwkv", model.tokenizer, task, i)
            measure(
                model, options, writer, i, trial, replica=replica, recording=recording
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("task", choices=tuple(population.SIZES))
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--replica", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    counts = REPLICATE if args.replica else population.SIZES
    stop = counts[args.task] if args.stop is None else args.stop
    run(
        args.data, args.fit, args.task, args.start, stop, args.out, replica=args.replica
    )
