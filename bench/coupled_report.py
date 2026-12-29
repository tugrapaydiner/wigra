"""Certify conditional read losses and match the independent RWKV trajectory."""

import argparse
import csv
from itertools import product
from math import ldexp
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np

from bench.archive import compare
from bench.assets import digest
from bench.coupled_solver import EXPANSIONS, FACTOR, Coupled, additive
from bench.retention_archive import read_json
from bench.retention_archive import verify as verify_rwkv
from bench.retention_pack import write_json, write_table
from bench.retention_report import details
from bench.retention_rows import require

REVISION = "9c242a1ee51a35561270a42bfcbdfe33f5e18c464fb57d85f45ba57b14b33a09"
# Pin the replay contract here so the verifier can check an independent
# writer and run without PyTorch, checkpoint loaders or compiled kernels.
DOCUMENTS = 8
LAYERS = (0, 4, 9, 14, 19, 23)
POSITIONS = (127, 383)
HEADS = 32
WIDTH = 2 * HEADS + 1
META = ("index", "unit", "layer", "position")
PLANS = ("chosen", "energy", "frozen")
CASE = (
    *META,
    "total",
    "limits",
    *PLANS,
    "grid",
    *(f"{label}{i}" for label in "ab" for i in range(3 * HEADS)),
)
GRAM = ("index", "layer", "position", "row", *(f"c{j}" for j in range(WIDTH)))
NAMES = (*PLANS, "diagonal", "separate", "local")
OUTPUT = (
    *META,
    "additive_plan",
    "separate_plan",
    "anchor",
    "witness",
    "shift",
    "expanded",
    "evaluated",
    "lower",
    "upper",
    *NAMES,
)
FIGURES = (*NAMES, "lower", "upper", "rounding")
IDENTITY = ("index", "layer", "position")


def digits(plan):
    return "".join(map(str, plan))


def table(path, fields, keys):
    rows = {}
    with path.open("r", encoding="ascii", newline="") as f:
        reader = csv.reader(f, strict=True)
        require(tuple(next(reader, ())) == fields, "unexpected columns")
        for line in reader:
            row = dict(zip(fields, line, strict=True))
            for col, s in row.items():
                if col in (*PLANS, "limits") and fields == CASE:
                    require(
                        len(s) == HEADS and set(s) <= set("012"),
                        "invalid action string",
                    )
                    continue
                require(len(s) <= 21 and str(int(s)) == s, "invalid integer")
                row[col] = int(s)
            key = tuple(row[c] for c in keys)
            require(key not in rows, "repeated row")
            rows[key] = row
    require(rows, "empty table")
    return rows


def sample():
    return set(product(range(DOCUMENTS), LAYERS, POSITIONS))


def collect(paths):
    cases = {}
    gram = {}
    for file, other in paths:
        observed = table(file, CASE, IDENTITY)
        matrices = table(other, GRAM, (*IDENTITY, "row"))
        require(
            observed.keys() <= sample() and not cases.keys() & observed.keys(),
            "invalid snapshot coverage",
        )
        require(
            matrices.keys() == {(*k, r) for k in observed for r in range(WIDTH)},
            "incomplete matrix",
        )
        cases.update(observed)
        gram.update(matrices)
    require(cases.keys() == sample(), "incomplete sample")
    return cases, gram


def check_data(cases, gram, key, ref):
    row = cases[key]
    require(
        all(row[m] == ref[m] for m in META) and row["total"] == ref["removals"],
        "different snapshot",
    )
    limits = list(map(int, row["limits"]))
    plans = {k: tuple(map(int, row[k])) for k in PLANS}
    require(
        max(plans["frozen"]) <= 1
        and all(v <= 1 + k for v, k in zip(limits, plans["frozen"], strict=True))
        and sum(a > b for a, b in zip(plans["chosen"], plans["frozen"], strict=True))
        == ref["transfers"]
        and sum(a != b for a, b in zip(plans["chosen"], plans["energy"], strict=True))
        == ref["energy_changes"],
        "different transfer or energy decisions",
    )
    raw = [[gram[(*key, i)][f"c{j}"] for j in range(WIDTH)] for i in range(WIDTH)]
    require(all(abs(x) <= 2**40 for r in raw for x in r), "overflowing Gram entry")
    data = np.array(raw, dtype=np.int64)
    require(not np.triu(data, 1).any(), "upper triangle must be zero")
    data += np.tril(data, -1).T
    require(
        np.all(data.diagonal() >= 0) and np.linalg.eigvalsh(data)[0] >= -WIDTH / 2 - 1,
        "invalid rounded Gram table",
    )
    problem = Coupled(data, limits, row["total"])
    for plan in plans.values():
        problem.score(plan)
    require(-1022 <= row["grid"] <= 830, "grid outside supported range")
    unit = ldexp(1.0, row["grid"])
    require(
        (data.max() >= 2**39 if data.any() else row["grid"] == -9), "noncanonical grid"
    )
    values = [row[f"{label}{i}"] for label in "ab" for i in range(3 * HEADS)]
    require(all(0 <= v < 2**60 for v in values), "invalid diagonal loss")
    prices, separate = np.array(values, dtype=np.int64).reshape(2, HEADS, 3)
    for i, c in enumerate(limits):
        require(
            not prices[i, c + 1 :].any()
            and not separate[i, c + 1 :].any()
            and not data[1 + 2 * i + c : 3 + 2 * i].any(),
            "inaccessible action",
        )
        # Check the distance to the zero-cut vector with Cauchy-Schwarz.
        for j in range(1, c + 1):
            x, y = int(separate[i, 0]), int(separate[i, j])
            k = 2 * i + j
            delta = abs(x + y - int(data[k, k]))
            require(
                max(0, delta - 2) ** 2 <= (2 * x + 1) * (2 * y + 1),
                "inconsistent projected norms",
            )
    plans["diagonal"] = additive(prices, limits, row["total"])
    for name, actions in plans.items():
        diagonal = unit * sum(int(prices[h, k]) for h, k in enumerate(actions))
        baseline = ref["hindsight" if name == "diagonal" else name]
        require(
            abs(diagonal - baseline) <= HEADS * unit + 1e-9 * baseline,
            "read loss disagrees with separate cut ledger",
        )
    plans["separate"] = additive(separate, limits, row["total"])
    return problem, plans, unit, prices, separate


def result(cases, gram, key, ref):
    problem, plans, unit, prices, separate = check_data(cases, gram, key, ref)
    bound = problem.bound()
    plans["local"] = bound.anchor
    loss = {k: FACTOR * problem.score(v) for k, v in plans.items()}
    witness = min((bound.feasible, *plans.values()), key=problem.score)
    optimum = FACTOR * problem.score(witness)
    require(
        bound.upper == FACTOR * problem.score(bound.feasible)
        and bound.lower <= optimum,
        "invalid search result",
    )
    row = {k: ref[k] for k in META}
    row.update(
        additive_plan=digits(plans["diagonal"]),
        separate_plan=digits(plans["separate"]),
        anchor=digits(bound.anchor),
        witness=digits(witness),
        shift=bound.shift,
        expanded=bound.expanded,
        evaluated=bound.evaluated,
        lower=bound.lower,
        upper=optimum,
        **loss,
    )
    stats = {k: unit * row[k] / FACTOR for k in FIGURES[:-1]}
    stats["rounding"] = (HEADS + 1) ** 2 * unit / 2
    for name, plan in plans.items():
        for level, matrix in (("channel", prices), ("head", separate)):
            stats[name, level] = unit * sum(
                int(matrix[h, v]) for h, v in enumerate(plan)
            )
    return row, stats


def summarize(rows, stats):
    """Each document contributes an equal average of its layer and position pairs."""
    documents = []
    for index in range(DOCUMENTS):
        values = [v for k, v in stats.items() if k[0] == index]
        documents.append({k: fmean(s[k] for s in values) for k in FIGURES})
    means = {k: fmean(d[k] for d in documents) for k in FIGURES}
    regret = {}
    for label in NAMES:
        differences = []
        for index in range(DOCUMENTS):
            keys = [key for key in stats if key[0] == index]
            differences.append(
                [
                    fmean(stats[key][label] - stats[key][k] for key in keys)
                    for k in ("upper", "lower")
                ]
            )
        regret[label] = [fmean(v) for v in zip(*differences, strict=True)]
    # Every document contributes exactly the same set of layers and positions.
    components = {}
    for label in NAMES:
        points = list(stats.values())
        channel = [x[label, "channel"] for x in points]
        head = [x[label, "head"] for x in points]
        joined = [x[label] for x in points]
        components[label] = {
            "diagonal": fmean(channel),
            "separate": fmean(head),
            "joint": fmean(joined),
            "within": fmean(a - b for a, b in zip(head, channel, strict=True)),
            "between": fmean(a - b for a, b in zip(joined, head, strict=True)),
        }
    return {
        "components": components,
        "grid_factor": FACTOR,
        "limit": EXPANSIONS,
        "cases": len(rows),
        "closed": sum(row["lower"] == row["upper"] for row in rows),
        "expansions": sum(row["expanded"] for row in rows),
        "evaluations": sum(row["evaluated"] for row in rows),
        "mean": means,
        "documents": documents,
        "regret": regret,
        "strictly_improved": {
            k: sum(row["upper"] < row[k] for row in rows) for k in NAMES
        },
    }


def certificates(rwkv, cases, gram):
    references = {
        tuple(r[k] for k in IDENTITY): r for r in details(rwkv / "cuts.csv", "cuts")
    }
    rows = []
    stats = {}
    for key in sorted(cases):
        row, stats[key] = result(cases, gram, key, references[key])
        rows.append(row)
    return rows, summarize(rows, stats)


def manifest(rwkv, folder):
    return {
        "schema": "wigra.coupled.v1",
        "revision": REVISION,
        "rwkv_manifest": digest(rwkv / "manifest.json"),
        "files": {
            name: digest(folder / name)
            for name in ("cases.csv", "gram.csv", "bounds.csv", "summary.json")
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
    require(read_json(folder / "manifest.json") == expected, "changed evidence")
    cases, gram = collect([(folder / "cases.csv", folder / "gram.csv")])
    rows, summary = certificates(rwkv, cases, gram)
    with (folder / "bounds.csv").open(encoding="ascii", newline="") as f:
        found = csv.reader(f, strict=True)
        require(tuple(next(found, ())) == OUTPUT, "changed bound columns")
        for row, actual in zip(rows, found, strict=True):
            require(actual == [str(row[k]) for k in OUTPUT], "different certificate")
    compare(summary, read_json(folder / "summary.json"))


def build(rwkv, dest, files):
    require(not dest.exists(), "destination must be new")
    cases, gram = collect((p, p.with_suffix(".gram.csv")) for p in files)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        write_table(folder / "cases.csv", CASE, (cases[k] for k in sorted(cases)))
        write_table(folder / "gram.csv", GRAM, (gram[k] for k in sorted(gram)))
        rows, summary = certificates(rwkv, cases, gram)
        write_table(folder / "bounds.csv", OUTPUT, rows)
        write_json(folder / "summary.json", summary)
        write_json(folder / "manifest.json", manifest(rwkv, folder))
        verify(rwkv, folder)
        require(not dest.exists(), "destination appeared during assembly")
        folder.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rwkv", type=Path, help="complete RWKV evidence directory")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--build", nargs="+", type=Path, metavar="CASES")
    args = parser.parse_args()
    if args.build:
        build(args.rwkv, args.folder, args.build)
    else:
        verify(args.rwkv, args.folder)
    print("Verified coupled read bounds against the RWKV trajectory.")
