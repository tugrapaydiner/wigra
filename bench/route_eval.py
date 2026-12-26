"""Choose additional depth from early activations, before either path is scored."""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import torch

from wigra.bolt import Cursor, load, prefill
from wigra.loop import prime
from wigra.route import RoutedReadout, choose, instability, project

from .assets import BOLT
from .bolt_eval import parameters
from .loop_cost import BRANCHES, BUDGET, QUERY, check_tower, state_bytes
from .loop_eval import bits, encode, score
from .loop_tasks import LENGTH, samples
from .route_cost import (
    CLOCK,
    METHODS,
    ROUTERS,
    charge,
    check_split,
    orders,
    papers,
    permutation,
)


def prepare(model, transform, example):
    prompt, probes = prefill(model, example.prompt)
    prefix = encode("guarded", prompt, probes, transform)
    # Randomize the questions within each group before any routing. The
    # original indices identify replacements and are only used in scoring.
    order = torch.as_tensor(permutation(example.unit))
    ids = torch.tensor(example.suffix)[order]
    cursor = Cursor(prefix, QUERY, BRANCHES)
    if ids.shape != (BRANCHES, QUERY) or len(example.choices) != 26:
        raise ValueError("different lookup shape")
    prime(model, cursor, ids[:, :-1])
    return cursor, ids[:, -1:], order.argsort()


def policy(name, early, late):
    if name in ("fisher", "gather", "stable"):
        x = instability(early, late)
        return -x if name == "stable" else x
    if name == "motion":
        return (late - early).var(dim=1, correction=0)
    if name == "entropy":
        return -(late.softmax(-1) * late.log_softmax(-1)).sum(-1)
    if name == "margin":
        a, b = late.softmax(-1).topk(2).values.unbind(-1)
        return b - a
    if name == "lottery":
        # The externally randomized input order breaks these ties.
        return torch.zeros_like(late[:, 0])
    raise ValueError(name)


def costs(cursor, state, method):
    payload = cursor.prefix.global_kv.nbytes
    if payload > BUDGET or cursor.nbytes != state_bytes(payload, BRANCHES, QUERY):
        raise ValueError("unexpected cache size")
    caps = charge(method)
    if (
        caps["gather_bytes"]
        and state.gather_bytes(8, compact=method != "gather") != caps["gather_bytes"]
    ):
        raise ArithmeticError("unaccounted batch gather")
    if cursor.seen != QUERY or state.early.nbytes != 49152:
        raise ArithmeticError("unexpected cursor or probe payload")
    return dict(global_bytes=payload, state_bytes=cursor.nbytes, **caps)


def evaluate(model, transform, ex):
    cursor, last, restore = prepare(model, transform, ex)
    state = RoutedReadout(model, cursor, last)
    first, second = state.probe(ex.choices)
    # Commit every mask before evaluating any alternative or using a label.
    routes = {name: choose(policy(name, first, second), 8, 4) for name in ROUTERS}
    fixed = {name: state.finish(name) for name in ("stock", "cycle")}
    for method in METHODS:
        if method in fixed:
            mask = torch.full((BRANCHES,), method == "cycle", dtype=torch.bool)
            hidden = reference = fixed[method]
        else:
            mask = routes[method]
            hidden = state.dispatch(mask)
            if method == "fisher" and not torch.equal(
                hidden, state.dispatch(mask, compact=False)
            ):
                raise ArithmeticError(
                    "different answers after removing duplicate prefix copies"
                )
            reference = torch.where(mask[:, None, None], fixed["cycle"], fixed["stock"])
        mismatch = (hidden != reference).flatten(1).any(1)[restore]
        scores = project(model, hidden, ex.choices)[restore]
        for i, r in enumerate(score(ex, scores)):
            sl = slice(8 * i, 8 * i + 8)
            yield dict(
                unit=ex.unit,
                method=method,
                **r,
                extended=bits(mask[restore][sl]),
                different=bits(mismatch[sl]),
                **costs(cursor, state, method),
            )


def time_answer(model, transform, ex):
    cursor, last, restore = prepare(model, transform, ex)
    outputs = {}
    for trial, order in orders():
        for j, name in enumerate(order):
            cursor.seen = QUERY - 1
            start = perf_counter_ns()
            state = RoutedReadout(model, cursor, last)
            if name in ROUTERS or name == "gather":
                mask = choose(policy(name, *state.probe(ex.choices)), 8, 4)
                hidden = state.dispatch(mask, compact=name != "gather")
            else:
                hidden = state.finish(name)
            y = project(model, hidden, ex.choices)[restore]
            ns = perf_counter_ns() - start
            key = "fisher" if name == "gather" else name
            if key not in outputs:
                outputs[key] = y.clone()
            if not torch.equal(y, outputs[key]):
                raise ArithmeticError("nonrepeatable lookup scores")
            if trial:
                yield dict(
                    trial=trial,
                    order=j,
                    method=name,
                    ns=ns,
                    threads=torch.get_num_threads(),
                    **costs(cursor, state, name),
                )
            del state, hidden, y


@torch.inference_mode()
def run(data, output, timing, first, count):
    torch.set_num_threads(CLOCK["threads"] if timing else 2)
    check_split(data)
    model, tok = load(data / BOLT)
    check_tower(model)
    transform, _ = parameters(
        SimpleNamespace(data=data, methods=["guarded"], length=LENGTH), BUDGET
    )
    items = papers()
    last = len(items) if count is None else first + count
    selected = [CLOCK["unit"]] if timing else items[first:last]
    if not 0 <= first < last <= len(items) or (timing and (first or count is not None)):
        raise ValueError("invalid paper range")
    run_one = time_answer if timing else evaluate
    writer = None
    with output.open("x", newline="") as f:
        for ex in samples(data, tok, selected, "ledger"):
            for row in run_one(model, transform, ex):
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                if timing and row["order"] == 0:
                    print("round", row["trial"], flush=True)
            f.flush()
            print(ex.unit, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--timing", action="store_true")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int)
    a = p.parse_args()
    run(a.data, a.output, a.timing, a.first, a.count)
