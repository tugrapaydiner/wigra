"""Check projection order measurements and compare the two independent replays."""

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
from itertools import product
from pathlib import Path

from scipy.stats import beta

from .archive import checksum, compare
from .assets import digest
from .carry_report import FITS, OUTCOME, checked
from .evidence import read, require, value
from .projection import DISCOVERY, ENGINES, LAYERS, METHODS, STEPS, units

FIXED = (
    "article",
    "method",
    "layer",
    "engine",
    "read_energy",
    "read_error",
    "changed",
    "expansions",
    "max_gain",
    "step",
    "head",
    "rank",
    "lambda_max",
    *OUTCOME,
)
FREE = ("article", "method", "engine", "state", *OUTCOME)
ALPHA = 0.01


def rows(path, fields):
    with path.open(newline="") as f:
        reader = csv.DictReader(f, strict=True)
        require(reader.fieldnames == list(fields), "unexpected fields")
        for raw in reader:
            require(None not in raw and all(raw.values()), "invalid row")
            row = {k: value(k, v) for k, v in raw.items()}
            for k in (
                "article",
                "tokens",
                "correct",
                "layer",
                "changed",
                "expansions",
                "step",
                "head",
                "rank",
                "state",
            ):
                if k in row:
                    require(type(row[k]) is int, "expected integer")
            require(
                row["tokens"] == STEPS
                and 0 <= row["correct"] <= STEPS
                and 0 <= row["second_half_sum"] <= row["nll_sum"],
                "invalid scores",
            )
            yield row


def load(directory, books, components=None):
    native = read(books, "pivot_pg")
    legacy = read(books, "pivot_replica")
    history = {
        (r["article"], r["method"], r["layer"]): r
        for r in checked(components or books / "numerics", books)
        if r["carry"] == "both"
    }
    cases = units()
    missing = set(product(cases, METHODS, LAYERS, ENGINES))
    fixed = {}
    for row in rows(directory / "layers.csv", FIXED):
        a, m, j, e = key = tuple(row[k] for k in FIXED[:4])
        require(key in missing, "duplicate or unexpected layer")
        missing.remove(key)
        require(
            all(row[z] == native[a, "", m][z] for z in OUTCOME),
            "different native trajectory",
        )
        require(row["read_energy"] > 0 and row["read_error"] >= 0, "invalid energy")
        n = STEPS * 32
        require(
            0 <= row["changed"] <= n and 0 <= row["expansions"] <= n,
            "invalid event count",
        )
        if m == "branch16x8":
            require(row["changed"] == 0, "fixed rank discrepancy")
        gain, lam, r = row["max_gain"], row["lambda_max"], row["rank"]
        require(
            0 <= row["step"] < STEPS and 0 <= row["head"] < 32 and 0 <= r <= 48,
            "invalid peak",
        )
        require(
            (row["step"] != 0 or r == 0) and 0 <= lam <= r * (1 + 1e-6),
            "invalid operator",
        )
        bound = max(1.0, lam - 1) ** (2 if e == "numpy" else 1)
        require(
            0 <= gain <= bound + 1e-8 and (gain > 1 + 1e-10) == (row["expansions"] > 0),
            "invalid amplification",
        )
        if e == "numpy" and (a, m, j) in history:
            require(
                all(
                    row[k] == history[a, m, j][k]
                    for k in ("changed", "read_error", "read_energy")
                ),
                "different original replay",
            )
        fixed[key] = row
    require(not missing, "missing layer")
    for a, m, j in product(cases, METHODS, LAYERS):
        require(
            len({fixed[a, m, j, e]["read_energy"] for e in ENGINES}) == 1,
            "different reference read",
        )
    first = cases[:DISCOVERY]
    free = {}
    remaining = set(product(first, METHODS))
    for row in rows(directory / "language.csv", FREE):
        key = row["article"], row["method"]
        require(
            key in remaining and row["engine"] == "numpy_ordered",
            "unexpected language score",
        )
        remaining.remove(key)
        require(
            row["state"] == legacy[key[0], "", key[1]]["state"] <= 2304 * 32 * 24,
            "different rank budget",
        )
        free[key] = row
    require(not remaining, "missing language score")
    return fixed, free, native, legacy


def relative(group):
    return math.sqrt(
        math.fsum(r["read_error"] for r in group)
        / math.fsum(r["read_energy"] for r in group)
    )


def compare_orders(fixed, subset, method):
    def select(e, ids):
        return [fixed[i, method, j, e] for i, j in product(ids, LAYERS)]

    estimates = {}
    per_book = {}
    for e in ENGINES:
        group = select(e, subset)
        per_book[e] = [relative(select(e, [i])) for i in subset]
        peak = max(group, key=lambda r: r["max_gain"])
        estimates[e] = {
            "pooled": relative(group),
            "median": statistics.median(per_book[e]),
            "max_book": max(per_book[e]),
            "changed": sum(r["changed"] for r in group),
            "expansions": sum(r["expansions"] for r in group),
            "largest": {
                k: peak[k]
                for k in (
                    "article",
                    "layer",
                    "step",
                    "head",
                    "rank",
                    "lambda_max",
                    "max_gain",
                )
            },
        }
    pairs = list(zip(per_book["numpy"], per_book["numpy_ordered"], strict=True))
    estimates.update(
        ordered_better=sum(a > b for a, b in pairs),
        ties=sum(a == b for a, b in pairs),
        books=len(subset),
    )
    return estimates


def analyze(directory, books, components=None):
    fixed, free, native, legacy = load(directory, books, components)
    first, second = units()[:DISCOVERY], units()[DISCOVERY:]
    result = {}
    for split, ids in (("original", first), ("additional", second)):
        result[split] = {m: compare_orders(fixed, ids, m) for m in METHODS}
    # Two-sided Clopper-Pearson intervals over the two policies. Ties do
    # not count as improvements. Only the additional books enter this test.
    tail = ALPHA / (2 * len(METHODS))
    for r in result["additional"].values():
        k, n = r["ordered_better"], len(second)
        lo = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
        hi = 1.0 if k == n else float(beta.isf(tail, k + 1, n - k))
        r["win_interval"] = [lo, hi]
        r["decision"] = (
            "passes" if lo > 0.5 else "refuted" if hi < 0.5 else "unresolved"
        )
    result["language"] = {}
    for e, table in (("native", native), ("numpy", legacy), ("numpy_ordered", free)):
        means = {}
        for m in METHODS:
            data = [
                table[i, m] if e == "numpy_ordered" else table[i, "", m] for i in first
            ]
            means[m] = math.fsum(r["nll_sum"] for r in data) / (STEPS * len(first))
        result["language"][e] = {
            "nll": means,
            "advantage": means["branch16x8"] - means["causal16x8"],
        }
    return result


def records(directory, books):
    return {
        "protocol": {
            "original": units()[:DISCOVERY],
            "additional": units()[DISCOVERY:],
            "alpha": ALPHA,
            "layers": list(LAYERS),
            "methods": list(METHODS),
            "steps": STEPS,
            "engines": list(ENGINES),
        },
        "reference": {
            k: digest(books / k)
            for k in (
                "pivot_pg.csv",
                "pivot_replica.csv",
                "numerics/carry.csv",
                "numerics/manifest.json",
            )
        },
        "evidence": {
            k: digest(directory / k)
            for k in ("layers.csv", "language.csv", "summary.json")
        },
    }


def verify(directory, books, data, history):
    manifest = json.loads((directory / "manifest.json").read_text())
    revision = manifest.pop("measurement_revision")
    fits = manifest.pop("fits")
    require(set(fits) == set(FITS), "unexpected fits")
    for v in (revision, *fits.values()):
        require(re.fullmatch("[0-9a-f]{64}", v), "invalid digest")
    compare(manifest, records(directory, books), "manifest")
    if history:
        root = Path(__file__).resolve().parents[1]
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", revision, "HEAD"],
            cwd=root,
            check=True,
        )
        subprocess.run(
            [
                "git",
                "diff",
                "--exit-code",
                "--quiet",
                revision,
                "HEAD",
                "--",
                "bench/projection.py",
                "bench/projection_report.py",
                "bench/replica.py",
                "bench/carry.py",
                "bench/recurrent.py",
                "bench/corpus.py",
                "wigra/rwkv.py",
                "cpp",
            ],
            cwd=root,
            check=True,
        )
    if data:
        for name in FITS:
            require(checksum(data / name) == fits[name], "different " + name)
    compare(
        analyze(directory, books), json.loads((directory / "summary.json").read_text())
    )
    print("Verified fixed-input projections, full-model scores and paired win counts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--books", type=Path)
    p.add_argument("--components", type=Path, help="component replay for a new run")
    p.add_argument("--output", type=Path)
    p.add_argument("--history", action="store_true")
    p.add_argument("--data", type=Path)
    args = p.parse_args()
    books = args.books or args.directory.parent
    if args.output:
        if args.history or args.data:
            p.error("use --history or --data with an existing release")
        result = analyze(args.directory, books, args.components)
        with args.output.open("x") as f:
            json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    else:
        if args.components:
            p.error("--components requires --output")
        verify(args.directory, books, args.data, args.history)
