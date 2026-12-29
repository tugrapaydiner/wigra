"""Compare inverse iteration and adaptive Ritz removal on matched RWKV states."""

import argparse
import csv
from pathlib import Path

import numpy as np

from bench import center, population, recurrent
from bench.assets import RWKV
from bench.corrections import make
from bench.inverse_design import CELLS, METHODS, START, STOP, depth, fixed
from bench.retention import Writer
from bench.rwkv_retention import measure
from wigra.rwkv import RWKV7
from wigra_affine import RitzMemory

# Record an input-rank histogram for each depth of the inverse solve.
HISTOGRAM = tuple(f"i{d}_r{j}" for d in (1, 3) for j in range(60))
PEAK = tuple(f"head{i}" for i in range(32))
FIELDS = (
    "task",
    "index",
    "unit",
    "method",
    "calls",
    "one_step",
    "work",
    "peak",
    "transfers",
    "surplus",
    "busiest",
    *PEAK,
    *HISTOGRAM,
)


def work_vector():
    """Product allowances at all possible incoming residual ranks."""
    from wigra_affine import _head_products, iteration_charges

    first = [_head_products(4, min(r, 58)) for r in range(60)]
    return np.array([first, iteration_charges(4)], dtype=np.int64)


class Trace(RitzMemory):
    def affine(self, *args):
        y, ranks, _ = super().affine(*args, trace=True)
        self.record(ranks - 4)
        return y


class Recorder:
    """Offline accounting for one full-sequence invocation in each layer."""

    def __init__(self, stream, task):
        self.writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        self.writer.writeheader()
        self.task = task
        self.work = work_vector()

    def start(self, index, trial):
        self.units = (index, trial.unit)
        self.length = len(trial.prefix) + len(trial.suffixes[0])
        self.rows = {}

    def attach(self, name, layer, quota, cell):
        if self.task not in ("text", "records"):
            raise ValueError("unexpected task")
        limit = cell.products

        def capture(r):
            if (
                r.shape != (self.length, 32)
                or layer in self.rows.setdefault(name, {})
                or r.min() < 0
                or r.max() > 59
                or np.maximum(r, 7).sum(1).max() > 495
            ):
                raise ValueError("invalid layer trace")
            before = np.zeros_like(r)
            before[1:] = r[:-1]
            delta = r - before
            if np.abs(delta).max() > 1:
                raise ArithmeticError("unexpected rank transition")
            bound = self.work[0, before].sum(1)
            if depth(name) == 1:
                one_step = np.ones(self.length, bool)
            elif name == "inverse":
                # Three single-ray steps fit the original two-ray allowance.
                one_step = np.zeros(self.length, bool)
            else:
                extra = self.work[1, before].sum(1)
                one_step = extra > center.PRODUCTS
                bound = np.where(one_step, bound, extra)
            if bound.max() > limit:
                raise ArithmeticError("excess per-token work")
            changes = np.minimum(delta.clip(min=0).sum(1), (-delta).clip(min=0).sum(1))
            surplus = (r - quota).clip(min=0)
            if fixed(name) and (changes.any() or surplus.any()):
                raise ArithmeticError("fixed-rank control moved slots")
            self.rows[name][layer] = (
                int(one_step.sum()),
                int(bound.sum()),
                int(bound.max()),
                int(changes.sum()),
                int(surplus.sum()),
                int(r.max()),
                sorted(before[bound.argmax()]),
                np.bincount(before[one_step].ravel(), minlength=60),
                np.bincount(before[~one_step].ravel(), minlength=60),
            )

        cell.record = capture

    def finish(self):
        """Include the incoming ranks for one update attaining the peak charge."""
        for name in METHODS[1:]:
            layers = self.rows[name]
            if set(layers) != set(range(24)):
                raise ValueError("incomplete rank table")
            arrays = list(zip(*layers.values(), strict=True))
            stats = (sum, sum, max, sum, sum, max)
            witness = arrays[6][np.argmax(arrays[2])]
            values = (
                self.task,
                *self.units,
                name,
                self.length * 24,
                *(fn(column) for fn, column in zip(stats, arrays[:6], strict=True)),
                *witness,
                *sum(arrays[7]),
                *sum(arrays[8]),
            )
            self.writer.writerow(dict(zip(FIELDS, values, strict=True)))
        self.rows.clear()


def factories(stats, recorder=None):
    """Use the original core, quotas, priorities and incoming write policy."""
    c = int(stats["core"])
    if c != 4:
        raise ValueError("expected the four-direction fit")
    _, slots, floor = center.layout(c)
    price = np.sqrt(center.relative(stats["slope"]) / center.relative(stats["price"]))

    def allocator(i, name):
        single = name == "inverse"
        hold = fixed(name)
        cell = (Trace if recorder else RitzMemory)(
            stats["basis"][i],
            c,
            stats["key"][i],
            np.ones((32, 64)) if single else stats["metric"][i],
            stats["value"][i],
            budget=center.BUDGET,
            max_products=center.PRODUCTS,
            quotas=stats["quotas"][i],
            floor=floor,
            fixed=hold,
            graph=single,
            iterations=depth(name),
            pivoted=not single and bool(CELLS[name][2]),
            anchor=0 if hold else 3,
            weights=() if hold else price[i],
        )
        if cell.residual_columns != slots or cell.state_bytes != 73677:
            raise ArithmeticError("different residual pool")
        if recorder:
            recorder.attach(name, i, stats["quotas"][i], cell)
        return cell

    options = {"dense": recurrent.factory("dense", 2304, None)}
    for method in METHODS[1:]:
        options[method] = lambda i, name=method: allocator(i, name)
    return options


def run(data, fit, task, start, stop, path):
    if not START[task] <= start < stop <= STOP[task]:
        raise ValueError("unexpected document range")
    arrays = population.load(data, data / "population.npz")
    with (
        path.open("x", newline="") as file,
        path.with_suffix(".work.csv").open("x", newline="") as trace,
    ):
        recorder = Recorder(trace, task)
        with np.load(fit, allow_pickle=False) as source:
            options = factories(dict(source), recorder)
        model = RWKV7(data / RWKV, options["dense"])
        writer = Writer(file, "rwkv", task)
        for i in range(start, stop):
            trial = make(arrays, "rwkv", model.tokenizer, task, i)
            recorder.start(i, trial)
            measure(model, options, writer, i, trial)
            recorder.finish()
            trace.flush()


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("task", choices=tuple(population.SIZES))
    parser.add_argument("path", type=Path)
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    first = START[args.task] if args.start is None else args.start
    last = STOP[args.task] if args.stop is None else args.stop
    run(args.data, args.fit, args.task, first, last, args.path)
