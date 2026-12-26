"""Hold every probe and write fixed and vary the load across heads."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .costs import check, stream_products
from .streams import Stream, build, score, unit

T, H, D, PHASE, BUDGET = 512, 8, 64, 128, 2304


def routes(seed):
    """Each pair has two source rows and two destination columns.

    At each step a permutation selects two cells of the 2 by 2 grid.
    Each address belongs to one cell throughout its entire lifetime.
    Routing by row or by column therefore keeps every question and its
    antecedent together, including the latest write to repeated keys.
    """
    rng = np.random.default_rng([seed, 83227])

    def vectors(*shape):
        return unit(rng.standard_normal((*shape, D), dtype=np.float32))

    words = vectors(256)
    keys = np.empty((T, H, D), dtype=np.float32)
    labels = np.empty((T, H), dtype=int)
    target = np.empty_like(labels)
    busy = np.empty_like(labels, dtype=bool)
    columns = np.empty_like(labels)
    times = np.arange(T)
    for pair in range(H // 2):
        initial = rng.integers(2)
        left = 2 * pair
        swap = rng.integers(2, size=T // 2)
        swap = np.column_stack((swap, 1 - swap)).ravel()
        for row in range(2):
            owner = left + row
            destination = left + (row ^ swap)
            columns[:, owner] = destination
            for phase in range(T // PHASE):
                hot = row == (initial ^ (phase % 2))
                n = 40 if hot else 4
                for side in range(2):
                    select = (times // PHASE == phase) & (destination == left + side)
                    visit = times[select]
                    # One visit per pair of consecutive positions. Visit all
                    # addresses first, then draw with replacement.
                    book = vectors(n)
                    codes = rng.integers(len(words), size=n)
                    order = np.r_[np.arange(n), rng.integers(n, size=len(visit) - n)]
                    keys[visit, owner] = book[order]
                    labels[visit, owner] = codes[order]
                    busy[visit, owner] = hot
                    last = np.full(n, -1)
                    for t, index in zip(visit, order, strict=True):
                        last[index] = t
                        valid = last[(last >= 0) & (last < t)]
                        target[t, owner] = rng.choice(valid) if len(valid) else t

    heads = np.arange(H)
    query = unit(keys[target, heads] + 0.20 * vectors(T, H))
    active = np.ones_like(busy)
    values = words[labels]
    answers = labels[target, heads]
    ages = times[:, None] - target
    rows = Stream(query, keys, values, active, ages, answers, words, busy)
    if not np.array_equal(columns[target, heads], columns):
        raise ArithmeticError("lookup crossed a routing boundary")

    # Each permutation is its own inverse.
    def route(a):
        return a[times[:, None], columns]

    cols = Stream(
        route(query),
        route(keys),
        route(values),
        active,
        route(ages),
        route(answers),
        words,
        route(busy),
    )
    return {"balanced": cols, "uneven": rows}


def evaluate(example, name):
    cell = build(name, BUDGET, H, D)
    products = check(stream_products(name, BUDGET, H, D, cell.state_bytes), BUDGET, H)
    scratch = cell.workspace_bytes
    out, widths, _ = cell.run(*example.inputs(0.985, 1.0), trace=True)
    if cell.state_bytes > H * BUDGET or cell.workspace_bytes != scratch:
        raise ArithmeticError("unexpected resource use")
    result = score(example, out)

    def gap(left, right):
        # The first phase has no preceding allocation to reverse.
        time = np.arange(T)
        active = (time >= PHASE) & (time % PHASE >= left) & (time % PHASE < right)
        ranks = widths[active]
        mask = example.hot[active]
        return float(ranks[mask].mean() - ranks[~mask].mean())

    return {
        **{
            k: result[k]
            for k in ("probes", "hits", "hot", "hot_hits", "far", "far_hits")
        },
        "state": cell.state_bytes,
        "products": products,
        "workspace": scratch,
        "static": cell.config_bytes,
        "active_max": int(widths.sum(1).max()),
        "early_gap": gap(0, 8),
        "middle_gap": gap(8, 32),
        "late_gap": gap(64, 128),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    args = parser.parse_args()
    with args.out.open("x", newline="") as out:
        writer = None
        order = np.random.default_rng(90253)
        for seed in range(args.first, args.first + args.count):
            for case, task in routes(seed).items():
                for name in order.permutation(args.methods):
                    result = {
                        "seed": seed,
                        "case": case,
                        "method": name,
                        "budget": BUDGET,
                        **evaluate(task, name),
                    }
                    if writer is None:
                        writer = csv.DictWriter(out, list(result), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(result)
            out.flush()
            print("seed", seed, flush=True)
