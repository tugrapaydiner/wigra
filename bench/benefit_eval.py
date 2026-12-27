"""Measure the value of an extra pass on new, disjoint lookup problems."""

import argparse
import csv
import shutil
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import torch

from wigra.bolt import load
from wigra.route import RoutedReadout, choose, project

from .assets import ASSETS, BOLT, digest
from .benefit import (
    BACKGROUND,
    FEATURES,
    FIT,
    HELD_OUT,
    LEARNED,
    OFFSET,
    POLICIES,
    TASKS,
    cost,
    decisions,
    fit,
    orders,
    read_features,
    responses,
)
from .bolt_eval import parameters
from .evidence import require
from .loop_cost import BRANCHES, BUDGET, QUERY, check_tower, state_bytes
from .loop_eval import bits, score
from .loop_tasks import LENGTH, ledger, samples
from .papers import articles, paragraphs
from .route_cost import ROUTERS
from .route_eval import policy, prepare


def background(data, download=False):
    repo, rev, folder, _ = ASSETS["papers"]
    path = data / folder / "train.parquet"
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".parquet.part")
        url = f"https://huggingface.co/{repo}/resolve/{rev}/qasper/train/0000.parquet"
        with urlopen(url, timeout=180) as stream, temporary.open("xb") as out:
            shutil.copyfileobj(stream, out)
        require(digest(temporary) == BACKGROUND, "background checksum")
        temporary.replace(path)
    require(digest(path) == BACKGROUND, "different background text")
    return pq.read_table(path, columns=["id", "full_text"]).to_pylist()


def body(row):
    return "\n\n".join(paragraphs(row))[:8192]


def audit(data, download=False):
    """Deduplicate before generating any labels. Use only the text as background."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(data / BOLT, local_files_only=True)

    def prefix(row):
        return tuple(tok.encode(body(row), add_special_tokens=False)[:512])

    old = [r for split in ("validation", "test") for _, r in articles(data, split)]
    prior = {prefix(r) for r in old if len(body(r)) == 8192}
    train = background(data, download)
    require(
        len({r["id"] for r in old + train}) == len(old) + len(train), "shared paper ID"
    )
    used = set()
    selected = []
    for i, row in enumerate(train):
        if len(body(row)) < 8192:
            continue
        first = prefix(row)
        require(len(first) == 512 and first not in prior, "shared background prefix")
        if first not in used:
            selected.append(i + OFFSET)
            used.add(first)
    require(selected == HELD_OUT and len(train) == 888, "different held-out set")
    return len(selected)


def examples(data, tok, group):
    rows = background(data)
    for u in group:
        raw = body(rows[u - OFFSET])
        ids = tok.encode(raw, add_special_tokens=False)
        require(len(raw) == 8192 and len(ids) >= LENGTH, "short paper background")
        yield ledger(u, [tok.bos_token_id, *ids], tok)


def features(early, late):
    """One query at a time. No group position, label or alternative output."""
    p, q = early.softmax(-1), late.softmax(-1)
    first, last = early.argmax(-1, keepdim=True), late.argmax(-1, keepdim=True)
    move = late - early
    projected = late + move
    gap = (
        projected.gather(1, last)
        - projected.scatter(1, last, -torch.inf).max(-1, keepdim=True).values
    )
    columns = [
        *(policy(name, early, late) for name in ROUTERS[:4]),
        policy("entropy", early, early),
        policy("margin", early, early),
        (first != last).float().flatten(),
        p.gather(1, last).flatten(),
        q.gather(1, first).flatten(),
        move.gather(1, last).flatten() - (q * move).sum(-1),
        gap.flatten(),
        policy("entropy", early, projected),
    ]
    return torch.stack(columns, dim=1).reshape(2, 8, len(FEATURES)).numpy()


def mask(method, probes, weights, x=None):
    if method in ROUTERS:
        return choose(policy(method, *probes), 8, 4)
    if x is None:
        x = features(*probes)
    return torch.from_numpy(decisions(method, x, weights).ravel())


def costs(state, cursor, name, n):
    size = cursor.prefix.global_kv.nbytes
    require(
        size <= BUDGET and cursor.nbytes == state_bytes(size, BRANCHES, QUERY),
        "cache budget",
    )
    work = cost(name, n)
    if 0 < n < 16:
        require(
            state.gather_bytes(max(n, 16 - n)) == work["gather_bytes"],
            "unexpected gather",
        )
    require(state.early.nbytes == 49152 and cursor.seen == QUERY, "wrong decoder state")
    return dict(global_bytes=size, state_bytes=cursor.nbytes, **work)


def stage(model, transform, ex, weights, emit):
    cursor, last, restore = prepare(model, transform, ex)
    state = RoutedReadout(model, cursor, last)
    probes = state.probe(ex.choices)
    x = features(*probes)
    for i, label in enumerate(TASKS):
        for j, row in enumerate(x[i]):
            emit(
                "fit" if weights is None else "probes",
                dict(
                    unit=ex.unit,
                    task=label,
                    row=j,
                    **dict(zip(FEATURES, row, strict=True)),
                ),
            )
    if weights is None:
        return
    masks = {name: mask(name, probes, weights, x) for name in (*ROUTERS, *LEARNED)}
    for name, m in masks.items():
        require(
            np.array_equal(m.numpy(), decisions(name, x, weights).ravel()),
            "different probe ranking",
        )
    # Only now evaluate both counterfactuals for scoring and the hindsight bound.
    fixed = {m: state.finish(m) for m in ("stock", "cycle")}
    for name in POLICIES:
        if name in fixed:
            extend = torch.full((16,), name == "cycle", dtype=torch.bool)
            y = ref = fixed[name]
        else:
            extend = masks[name]
            y = state.dispatch(extend)
            ref = torch.where(extend[:, None, None], fixed["cycle"], fixed["stock"])
        mismatch = (y != ref).flatten(1).any(1)[restore]
        z = project(model, y, ex.choices)[restore]
        charges = costs(state, cursor, name, int(extend.sum()))
        for i, row in enumerate(score(ex, z)):
            sl = slice(8 * i, 8 * i + 8)
            emit(
                "outcomes",
                dict(
                    unit=ex.unit,
                    method=name,
                    **row,
                    extended=bits(extend[restore][sl]),
                    different=bits(mismatch[sl]),
                    **charges,
                ),
            )


def time_answer(model, transform, ex, weights, emit, order):
    cursor, last, restore = prepare(model, transform, ex)
    counts = {}
    for j, name in enumerate(order):
        cursor.seen = QUERY - 1
        start = perf_counter_ns()
        state = RoutedReadout(model, cursor, last)
        if name in ("stock", "cycle"):
            y = state.finish(name)
        else:
            extend = mask(name, state.probe(ex.choices), weights)
            y = state.dispatch(extend)
        scores = project(model, y, ex.choices)[restore]
        ns = perf_counter_ns() - start
        n = (
            (16 if name == "cycle" else 0)
            if name in ("stock", "cycle")
            else int(extend.sum())
        )
        counts[name] = n
        require(torch.isfinite(scores).all(), "nonfinite timed scores")
        if ex.unit:
            emit(
                "timing",
                dict(
                    unit=ex.unit,
                    order=j,
                    method=name,
                    ns=ns,
                    threads=torch.get_num_threads(),
                    **costs(state, cursor, name, n),
                ),
            )
        del y, state, scores
    require(counts["gain"] == counts["count"], "different quotas")


@torch.inference_mode()
def run(args):
    timing = args.mode == "timing"
    torch.set_num_threads(4 if timing else 2)
    weights = None
    if args.mode != "fit":
        weights = fit(
            read_features(args.fit or args.output / "fit.csv", FIT),
            responses(args.base),
        )
    model, tok = load(args.data / BOLT)
    check_tower(model)
    transform, _ = parameters(
        SimpleNamespace(data=args.data, methods=["guarded"], length=LENGTH), BUDGET
    )
    args.output.mkdir(exist_ok=True, parents=True)
    with ExitStack() as handles:
        writers = {}

        def emit(name, row):
            if name not in writers:
                f = handles.enter_context(
                    (args.output / (name + ".csv")).open("x", newline="")
                )
                w = csv.DictWriter(f, list(row), lineterminator="\n")
                w.writeheader()
                writers[name] = (w, f)
            writers[name][0].writerow(row)

        if timing:
            phases = dict(orders())
            items = samples(args.data, tok, list(phases), "ledger")
        else:
            pool = FIT if weights is None else HELD_OUT
            last = args.first + args.count if args.count is not None else len(pool)
            require(0 <= args.first < last <= len(pool), "invalid paper range")
            group = pool[args.first : last]
            items = (
                samples(args.data, tok, group, "ledger")
                if weights is None
                else examples(args.data, tok, group)
            )
        for ex in items:
            if timing:
                time_answer(model, transform, ex, weights, emit, phases[ex.unit])
            else:
                stage(model, transform, ex, weights, emit)
            for _, file in writers.values():
                file.flush()
            print(ex.unit, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("mode", choices=["prepare", "fit", "evaluate", "timing"])
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--base", type=Path, default=Path("results"))
    p.add_argument("--fit", type=Path)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int)
    args = p.parse_args()
    if args.mode == "prepare":
        print("Verified backgrounds", audit(args.data, True))
    else:
        if args.output is None or (
            args.mode == "timing" and (args.first or args.count is not None)
        ):
            p.error("expected an output directory and a valid paper range")
        run(args)
