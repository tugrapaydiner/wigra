"""Verify the factorial RWKV diagnostic against the original C4 run."""

import argparse
import csv
from math import log1p, prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench.archive import compare
from bench.assets import digest
from bench.inverse_design import (
    CELLS,
    DRAWS,
    EFFECTS,
    FACTORS,
    LENGTH,
    METHODS,
    ORIGINAL,
    PAIRS,
    START,
    STOP,
    fixed,
)
from bench.inverse_design import depth as requested
from bench.retention_archive import read_json
from bench.retention_archive import verify as verify_rwkv
from bench.retention_design import COLUMNS, PLANS
from bench.retention_pack import write_json, write_table
from bench.retention_report import descriptive, resources
from bench.retention_rows import metrics, read, require, rows
from bench.retention_rows import resources as budget
from bench.retention_stats import (
    ENDPOINTS,
    RECALL,
    SEED,
    bootstrap,
    bounded,
    classify,
    envelope,
)

REVISION = "7490956de9ea8d5668fdee910a036b4d782126cf45a2202aac1afcff6b575114"
LIMIT = {
    m: 2097152 if requested(m) == 3 and m != "inverse" else 2096534 for m in METHODS[1:]
}
PEAK = tuple(f"head{i}" for i in range(32))
HIST = tuple(f"i{d}_r{j}" for d in (1, 3) for j in range(60))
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
    *HIST,
)


def work_rows(files):
    for path in files:
        with path.open(newline="") as f:
            reader = csv.reader(f, strict=True)
            require(tuple(next(reader, ())) == FIELDS, "unexpected work columns")
            count = 0
            for values in reader:
                r = dict(zip(FIELDS, values, strict=True))
                for k, v in r.items():
                    if k not in ("task", "method"):
                        require(
                            v.isascii() and v.isdecimal() and str(int(v)) == v,
                            "invalid work count",
                        )
                        r[k] = int(v)
                count += 1
                yield r
            require(count, "empty work file")


def charge(rank, refined):
    """Expand the product bound for c=4 independently of the model code."""
    n = min(rank + 1, 59)
    base = 5824 + 1578 * n + 36 * n * n + n * (n + 1) * (n + 2) // 3
    return base + (4 * n * n + 20 * n + 4 if refined else 0)


def validate_work(r):
    name, calls, one_step = r["method"], r["calls"], r["one_step"]
    require(calls == 24 * LENGTH[r["task"]] and one_step <= calls, "layer count")
    require(
        r["transfers"] <= 16 * calls
        and r["surplus"] <= 271 * calls
        and r["busiest"] <= 59,
        "rank changes",
    )
    if fixed(name):
        require(
            r["transfers"] == r["surplus"] == 0
            and one_step == (calls if requested(name) == 1 else 0),
            "fixed quota or iteration count",
        )
    elif requested(name) == 1:
        require(one_step == calls, "unrequested iteration")
    total = 0
    for depth, count in ((1, one_step), (3, calls - one_step)):
        hist = [r[f"i{depth}_r{j}"] for j in range(60)]
        require(
            sum(hist) == 32 * count
            and sum(max(7, j) * f for j, f in enumerate(hist)) <= 495 * count,
            "rank histogram",
        )
        require(not any(hist[r["busiest"] + 1 :]), "unexpected high rank")
        first = sum(charge(j, False) * f for j, f in enumerate(hist))
        third = sum(charge(j, True) * f for j, f in enumerate(hist))
        if depth == 1 and requested(name) == 3:
            require(third >= (2097152 + 1) * count, "unnecessary fallback")
        subtotal = first if depth == 1 or name == "inverse" else third
        require(subtotal <= count * r["peak"], "mean exceeds peak")
        total += subtotal
    require(
        total == r["work"] and r[f"i{requested(name)}_r0"] >= 24 * 32,
        "inconsistent work or reset",
    )
    witness = [r[k] for k in PEAK]
    require(
        witness == sorted(witness)
        and witness[-1] <= r["busiest"]
        and sum(max(j, 7) for j in witness) <= 495,
        "peak allocation",
    )
    full = sum(charge(j, True) for j in witness)
    depth = 3 if requested(name) == 3 and (full <= 2097152 or name == "inverse") else 1
    price = sum(charge(j, depth == 3 and name != "inverse") for j in witness)
    require(price == r["peak"] <= LIMIT[name], "peak witness")
    require(
        all(witness.count(j) <= r[f"i{depth}_r{j}"] for j in set(witness)),
        "unobserved peak ranks",
    )


def pair(rwkv, score_files, work_files):
    primary = read(PLANS["rwkv"], [rwkv / "scores.csv"])

    def sample(method):
        return {t: primary[method][t][a : STOP[t]] for t, a in START.items()}

    records = {m: sample(m) for m in ("dense", *ORIGINAL)}
    valid = {(t, i) for t, a in START.items() for i in range(a, STOP[t])}

    def gather(data, names):
        table = {}
        for r in data:
            t, i, m = r["task"], r["index"], r["method"]
            key = t, i, m
            require(
                (t, i) in valid and m in names and key not in table,
                "unexpected or repeated document",
            )
            require(r["unit"] == primary["dense"][t][i]["unit"], "different document")
            table[key] = r
        require(len(table) == len(valid) * len(names), "incomplete sample")
        return table

    scores = gather(rows(score_files), ("dense", *LIMIT))
    work = gather(work_rows(work_files), LIMIT)
    for (t, i, m), r in scores.items():
        dense = primary["dense"][t][i]
        if m == "dense":
            require(r == dense, "changed dense reference")
            continue
        metrics(r)
        budget(r)
        require(
            r["model"] == "rwkv"
            and r["state"] == 24 * 73677
            and r["products"] == LIMIT[m],
            "deployment format",
        )
        disagree = r["tokens"] - r["agree"]
        require(abs(r["correct"] - dense["correct"]) <= disagree, "invalid agreement")
        if t == "records":
            changed = 0
            for field in ("hit_mask", "stale_mask"):
                changed |= int(dense[field], 2) ^ int(r[field], 2)
            require(changed.bit_count() <= disagree, "different probe count")
        validate_work(work[t, i, m])
    for m in LIMIT:
        records[m] = {
            t: [scores[t, i, m] for i in range(a, STOP[t])] for t, a in START.items()
        }
    return records, scores, work


def lattice(x, denom):
    """Exact empirical resampling of averages in multiples of 1/32."""
    counts = np.rint(x * 32).astype(int)
    require(
        np.array_equal(x * 32, counts) and np.all(abs(counts) <= 32),
        "incorrect factor lattice",
    )
    n = len(x)
    first = int(counts.min())
    hist = np.bincount(counts - first)
    total = n**n
    bits = total.bit_length()
    polynomial = sum(int(v) << (bits * j) for j, v in enumerate(hist)) ** n
    mask = (1 << bits) - 1
    cdf = 0
    limits = []
    for j in range(n * (len(hist) - 1) + 1):
        cdf += polynomial & mask
        polynomial >>= bits
        while len(limits) < 2 and cdf * denom >= (
            total if not limits else (denom - 1) * total
        ):
            limits.append((first * n + j) / (32 * n))
    require(
        not polynomial and cdf == total and len(limits) == 2, "incomplete exact law"
    )
    return limits


def contrasts(records):
    """Compare named pairs and all seven orthogonal factorial contrasts."""

    def values(name, key):
        task = "records" if key in RECALL else "text"
        field = {"perplexity": "nll", "overall": "correct"}.get(key, key)
        den = (8 if key == "overall" else 4) if key in RECALL else 1
        return np.array([r[field] for r in records[name][task]]) / den

    size = (len(PAIRS) + len(EFFECTS)) * len(ENDPOINTS)
    denominator = 200 * size
    tail = 1 / denominator
    result = {k: {} for k in ENDPOINTS}
    target = {
        "kl": 0.0,
        "perplexity": -log1p(0.005),
        "changed": 0.01,
        "overall": 0.01,
        "unchanged": -0.01,
        "stale": -0.01,
    }
    for discrete_task in (False, True):
        columns = []
        ids = []
        for key in ENDPOINTS:
            if (key in RECALL) != discrete_task:
                continue
            sign = -1 if key in ("kl", "perplexity", "stale") else 1
            data = {name: values(name, key) for name in ("inverse", *CELLS)}
            for a, b, margin in PAIRS:
                x, y = data[a], data[b]
                v = (1 - margin) * y - x if key == "kl" else sign * (x - y)
                columns.append(v)
                ids.append((key, f"{a}-{b}", target[key]))
            for term in EFFECTS:
                signs = {
                    name: prod(2 * cell[FACTORS.index(f)] - 1 for f in term)
                    for name, cell in CELLS.items()
                }
                require(sum(signs.values()) == 0, "unbalanced factorial contrast")
                effect = sum(signs[name] * data[name] for name in CELLS) / 4
                columns.append(sign * effect)
                ids.append((key, "*".join(term), 0.0))
        matrix = np.stack(columns, axis=1)
        if discrete_task:
            exact = np.array([lattice(v, denominator) for v in columns])
            limits = envelope(matrix, exact.T, tail).clip(-1, 1)
        else:
            limits = bootstrap(matrix, tail, [SEED, 3], draws=DRAWS)
        for i, (key, label, threshold) in enumerate(ids):
            v = columns[i]
            interval = limits[i]
            info = {"mean": float(v.mean()), "threshold": threshold}
            if discrete_task:
                robust = bounded(v, tail)
                info["exact_bootstrap"] = exact[i].tolist()
                info["bounded"] = robust.tolist()
                if np.ptp(v) == 0:
                    interval = robust
            else:
                require(np.ptp(v) > 0, "constant unbounded contrast")
            info["interval"] = interval.tolist()
            info["decision"] = classify(interval - threshold)
            result[key][label] = info
    require(sum(map(len, result.values())) == size, "missing contrasts")
    return result


def report(rwkv, folder):
    records, _, work = pair(rwkv, [folder / "scores.csv"], [folder / "work.csv"])
    totals = {}
    for name in LIMIT:
        totals[name] = {}
        for t, a in START.items():
            group = [work[t, i, name] for i in range(a, STOP[t])]
            calls = sum(r["calls"] for r in group)

            def rate(k, group=group, calls=calls):
                return sum(r[k] for r in group) / calls

            totals[name][t] = {
                "layer_updates": calls,
                "mean_products": rate("work"),
                "peak_products": max(r["peak"] for r in group),
                "fallback_updates": sum(r["one_step"] for r in group)
                if requested(name) == 3
                else 0,
                "max_rank": max(r["busiest"] for r in group),
                "mean_transfers": rate("transfers"),
                "mean_above_quota": rate("surplus"),
            }
    return {
        "start": START,
        "stop": STOP,
        "family_error": 0.01,
        "pairs": [list(a) for a in PAIRS],
        "draws": DRAWS,
        "cells": {m: list(v) for m, v in CELLS.items()},
        "effects": [list(term) for term in EFFECTS],
        "contrasts": contrasts(records),
        "descriptive": descriptive(records),
        "resources": resources(records),
        "work": totals,
    }


def manifest(rwkv, folder):
    return {
        "schema": "wigra.inverse.v1",
        "revision": REVISION,
        "rwkv_manifest": digest(rwkv / "manifest.json"),
        "files": {
            name: digest(folder / name)
            for name in ("scores.csv", "work.csv", "summary.json")
        },
    }


def verify(rwkv, folder):
    verify_rwkv(rwkv, "rwkv")
    expected = manifest(rwkv, folder)
    require(
        {p.name for p in folder.iterdir()} == {"manifest.json", *expected["files"]}
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "wrong file inventory",
    )
    require(
        expected == read_json(folder / "manifest.json"), "different inputs or outputs"
    )
    compare(report(rwkv, folder), read_json(folder / "summary.json"))


def build(rwkv, dest, files):
    require(not dest.exists(), "destination must be new")
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp)
        _, scores, work = pair(rwkv, files, [p.with_suffix(".work.csv") for p in files])
        for name, fields, table in (
            ("scores.csv", COLUMNS, scores),
            ("work.csv", FIELDS, work),
        ):
            write_table(folder / name, fields, (table[k] for k in sorted(table)))
        write_json(folder / "summary.json", report(rwkv, folder))
        write_json(folder / "manifest.json", manifest(rwkv, folder))
        verify(rwkv, folder)
        require(not dest.exists(), "destination appeared during assembly")
        folder.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rwkv", type=Path, help="complete RWKV evidence directory")
    p.add_argument("folder", type=Path)
    p.add_argument("--build", nargs="+", type=Path, metavar="SCORES")
    args = p.parse_args()
    if args.build:
        build(args.rwkv, args.folder, args.build)
    else:
        verify(args.rwkv, args.folder)
    print("Verified factorial contrasts, dense references and product bounds.")
