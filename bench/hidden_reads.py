"""Measure interactions at eight possible reads of one fixed Bolt prefix."""

import argparse
import csv
from pathlib import Path

import torch

from bench import population
from bench.assets import BOLT
from bench.bolt_retention import Encoders
from bench.corrections import make
from bench.forecast_audit import LIMIT, POLICIES, Diagnostic, _attend, _weights
from wigra.bolt import SOURCES, Cursor, load, prefill

COLUMNS = (
    "task",
    "index",
    "unit",
    "read",
    "layer",
    "key",
    "value",
    "key_planes",
    "value_planes",
    "error",
    "energy",
)


def split_reads(x, task):
    """Eight successive text windows or eight separate record branches."""
    steps = 8 if task == "text" else 32
    if x.ndim != 2 or x.shape[1] != 512 or len(x) % (8 * steps):
        raise ValueError("wrong attention shape")
    return x.view(8, -1).double().square().sum(1).tolist()


@torch.inference_mode()
def measure(model, encoders, task, index, trial):
    if not 0 <= index < LIMIT:
        raise ValueError("unexpected document index")
    branches = 1 if task == "text" else 8
    steps = 64 if task == "text" else 32
    if (
        task not in population.SIZES
        or len(trial.suffixes) != branches
        or any(len(x) != steps for x in trial.suffixes)
    ):
        raise ValueError("unexpected read dimensions")
    # Fix the library and its rates before looking at any future queries.
    dense, q = prefill(model, trial.prefix, 16)
    library = {
        name: encoders.encode(name, model, dense, q, {})[0].global_kv
        for name in POLICIES
    }
    trace = Diagnostic(None)
    trace.start()
    trace.dense(Cursor(dense, steps, branches), model, trial.suffixes)
    observations = []
    for layer in SOURCES:
        query = torch.cat(trace.query[layer], dim=2).float()
        if query.shape != (branches, steps, 40 if layer == SOURCES[-1] else 8, 512):
            raise ValueError("incomplete global attention trace")
        tail = trace.tail[layer]
        key, value = dense.global_kv.read(layer).float()
        reference = _attend(_weights(query, tail, key), value)
        energy = split_reads(reference, task)
        variants = {label: kv.read(layer).float() for label, kv in library.items()}

        def planes(label, role, source=layer):
            return int(library[label].rows[source, role].precision.sum())

        for left, (k, _) in variants.items():
            scores = _weights(query, tail, k)
            for right, (_, v) in variants.items():
                errors = split_reads(reference - _attend(scores, v), task)
                counts = planes(left, 0), planes(right, 1)
                for j, (loss, power) in enumerate(zip(errors, energy, strict=True)):
                    observations.append(
                        (
                            task,
                            index,
                            trial.unit,
                            j,
                            layer,
                            left,
                            right,
                            *counts,
                            loss,
                            power,
                        )
                    )
    return observations


def run(data, task, path, start, stop):
    if not 0 <= start < stop <= LIMIT:
        raise ValueError("invalid range")
    arrays = population.load(data, data / "population.npz")
    model, tok = load(data / BOLT)
    encoders = Encoders(data, 1024 if task == "text" else 2048, POLICIES)
    with path.open("x", newline="") as stream:
        output = csv.writer(stream, lineterminator="\n")
        output.writerow(COLUMNS)
        for index in range(start, stop):
            example = make(arrays, "bolt", tok, task, index)
            output.writerows(measure(model, encoders, task, index, example))
            stream.flush()
            print(task, index, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("task", choices=tuple(population.SIZES))
    p.add_argument("path", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=LIMIT)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.task, args.path, args.start, args.stop)
