"""Diagnose obsolete answers and ablate explicit letter positions in global KV."""

import argparse
import csv
import re
from pathlib import Path

import torch

from wigra.bolt import SOURCES, DenseKV, Prefix, load, prefill

from . import tasks
from .assets import BOLT
from .bolt_eval import compress_method, measure, parameters


def positions(tok, example):
    """Recover the two label-token positions for each ID from the prefix."""
    pattern = r"\nRecord ([0-9]{5}) has access letter ([A-Z])\.\n"
    records = {}
    for match in re.finditer(pattern, tok.decode(example.prefix)):
        key, letter = match.groups()
        part = tok.encode(match.group(), add_special_tokens=False)
        code = example.candidates[ord(letter) - ord("A")]
        if part.count(code) != 1:
            raise ValueError("ambiguous label token")
        starts = [
            i
            for i, item in enumerate(example.prefix)
            if item == part[0] and example.prefix[i : i + len(part)] == part
        ]
        if len(starts) != 1:
            raise ValueError("nonunique record text")
        position = starts[0] + part.index(code)
        if position >= len(example.prefix) - 512 or example.prefix[position] != code:
            raise ValueError("invalid letter position")
        records.setdefault(key, []).append((position, code))
    if len(records) != 16 or any(len(pair) != 2 for pair in records.values()):
        raise ValueError("expected two letters for each of 16 records")
    old, new = zip(*records.values(), strict=True)
    previous = [item[0] for item in old]
    current = [item[0] for item in new]
    if max(previous) >= min(current):
        raise ValueError("records are out of order")
    stale = []
    for suffix, gold in zip(example.suffixes, example.targets, strict=True):
        ids = set(re.findall(r"record ([0-9]{5})", tok.decode(suffix)))
        if len(ids) != 1:
            raise ValueError("expected a single queried ID")
        (_, a), (_, b) = records[ids.pop()]
        if a == b or b != gold:
            raise ValueError("inconsistent overwrite target")
        stale.append(a)
    return stale, previous, current


def remove(prefix, indices):
    """Delete only explicit global slots. Keep the original RoPE positions."""
    keep = torch.ones(prefix.length, dtype=torch.bool)
    keep[indices] = False
    pairs = {i: prefix.global_kv.read(i)[:, keep] for i in SOURCES}
    return Prefix(prefix.length, prefix.local, DenseKV(pairs))


def classify(lp, example, stale):
    choices = torch.tensor(example.candidates)
    selected = choices[lp[:, choices].argmax(1)]
    old = torch.tensor(stale)
    gold = torch.tensor(example.targets)
    row = torch.arange(len(stale))
    before = lp[row, old].double()
    after = lp[row, gold].double()
    return {
        "obsolete": "".join(str(int(x)) for x in selected == old),
        "stale_nll_sum": float(-before.sum()),
        "latest_probability_sum": float((after - before).sigmoid().sum()),
    }


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    model, tok = load(args.data / BOLT)
    budget = int(6 * args.length * 512 * args.bits / 8)
    transform, svd = parameters(args, budget)
    samples = tasks.records(
        args.data, tok, args.split, args.length, args.count, args.seed, overwrite=True
    )
    with args.out.open("x", newline="") as f:
        writer = None
        for sample in samples:
            prefix, q = prefill(model, sample.prefix, args.obs)
            stale, previous, current = positions(tok, sample)
            for method in args.methods:
                packed = compress_method(method, prefix, q, budget, transform, svd)
                if method != "dense" and packed.global_kv.nbytes > budget:
                    raise ArithmeticError("oversized cache")
                for case, indices in (
                    ("intact", None),
                    ("drop_old", previous),
                    ("drop_new", current),
                ):
                    given = packed if indices is None else remove(packed, indices)
                    lp, result = measure(model, sample, given)
                    row = {
                        "unit": sample.unit,
                        "case": case,
                        "method": method,
                        "tokens": result["tokens"],
                        "answers": result["answers"],
                        "nll_sum": result["nll_sum"],
                        **classify(lp, sample, stale),
                    }
                    if writer is None:
                        writer = csv.DictWriter(f, list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
            f.flush()
            print("article", sample.unit, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--obs", type=int, default=16)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--count", type=int)
    p.add_argument("--bits", type=float, default=3.125)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--split", choices=["test", "validation"], required=True)
    run(p.parse_args())
