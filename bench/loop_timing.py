"""Warm CPU latency of matched Bolt schedules on one fixed lookup batch."""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import torch

from wigra.bolt import Cursor, prefill
from wigra.loop import hidden, prime

from .footprint import parameter_bytes, static_bytes
from .loop_cost import BRANCHES, CODECS, DEPTH, QUERY, TIMING, orders
from .loop_eval import encode, letters, setup
from .loop_tasks import LENGTH, samples


@torch.inference_mode()
def measure(model, example, transform, gates):
    """Randomize stages independently of the order imposed by data flow.

    Cache the inputs to each stage before timing. Keep the returned tensors
    alive until the clock has stopped. Verify repeatability outside the clock.
    """
    prefix, queries = prefill(model, example.prompt)
    ids = torch.tensor(example.suffix)
    if ids.shape != (BRANCHES, QUERY):
        raise ValueError("different question lengths")
    known, last = ids[:, :-1], ids[:, -1:]
    weights = parameter_bytes(model.parameters())[1]
    cursors, scratch, tables = {}, {}, {}
    for codec in CODECS["ledger"]:
        cache = encode(codec, prefix, queries, transform)
        tables[codec] = static_bytes(
            "guarded" if codec == "visits" else codec, transform, None, LENGTH
        )
        cursors[codec] = Cursor(cache, QUERY, BRANCHES)
        prime(model, cursors[codec], known)
        scratch[codec] = Cursor(cache, QUERY, BRANCHES)

    reference = {}
    for trial, jobs in orders():
        for order, (stage, codec, path) in enumerate(jobs):
            cursor = cursors[codec]
            work = scratch[codec]
            work.seen = 0
            cursor.seen = QUERY - 1
            start = perf_counter_ns()
            if stage == "prefill":
                result = prefill(model, example.prompt)
            elif stage == "encode":
                result = encode(codec, prefix, queries, transform)
            elif stage == "prime":
                result = prime(model, work, known)
            elif stage == "full":
                result = work.hidden(model, known)
            else:
                y = hidden(model, cursor, last, path, gates=gates)
                result = letters(model, y, example.choices)
            ns = perf_counter_ns() - start

            if stage in ("prime", "full"):
                if work.seen != QUERY - 1 or any(
                    not torch.equal(t[..., :-1, :], cursor.tail[i][..., :-1, :])
                    for i, t in work.tail.items()
                ):
                    raise ArithmeticError("different cache on known tokens")
            elif stage == "answer":
                del y
                if trial == 0:
                    reference[codec, path] = result.clone()
                if cursor.seen != QUERY or not torch.equal(
                    reference[codec, path], result
                ):
                    raise ArithmeticError("nonrepeatable decode")
            elif stage == "encode" and result.nbytes != cursor.prefix.nbytes:
                raise ArithmeticError("nonrepeatable payload")
            del result
            if trial:
                gate_size = gates[path].nbytes if path and DEPTH[path][3] else 0
                yield {
                    "trial": trial,
                    "order": order,
                    "stage": stage,
                    "codec": codec,
                    "path": path,
                    "ns": ns,
                    "threads": torch.get_num_threads(),
                    "global_bytes": cursor.prefix.global_kv.nbytes,
                    "state_bytes": cursor.nbytes,
                    "static_bytes": tables[codec] + gate_size,
                    "weight_bytes": weights,
                }


def run(data, output):
    model, tokenizer, transform, gates = setup(data, TIMING["threads"])
    example = next(samples(data, tokenizer, [TIMING["paper"]], "ledger"))
    writer = None
    with output.open("x", newline="") as f:
        for record in measure(model, example, transform, gates):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(record), lineterminator="\n")
                writer.writeheader()
            writer.writerow(record)
            if record["order"] == 0:
                f.flush()
                print("round", record["trial"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
