"""Recompute the component replay diagnostic against the original PG-19 scores."""

import argparse
import csv
import json
import math
import re
import subprocess
from itertools import product
from pathlib import Path

from .archive import checksum, compare
from .assets import ASSETS, digest
from .carry import CARRY, LAYERS, METHODS
from .evidence import read, require, value

FITS = ("calibration.npz", "forecast.npz", "quotas-16-compactx8.npz")
PARTS = ("read", "core", "residual")
COUNTS = ("changed", "transfers", "unequal_steps")
OUTCOME = ("tokens", "correct", "nll_sum", "second_half_sum")
FIELDS = [
    "article",
    "method",
    "layer",
    "carry",
    *(p + "_energy" for p in PARTS),
    *COUNTS,
    *(p + "_error" for p in PARTS),
    *OUTCOME,
]


def checked(directory, books):
    original = read(books, "pivot_pg")
    replica = read(books, "pivot_replica")
    ids = sorted({u for u, _, _ in replica})
    require(
        len(ids) == 12 and set(replica) == set(product(ids, [""], METHODS)),
        "replica subset",
    )
    missing = set(product(ids, METHODS, LAYERS, CARRY))
    rows = {}
    with (directory / "carry.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == FIELDS, "unexpected fields")
        for raw in reader:
            require(None not in raw and None not in raw.values(), "invalid row")
            row = {k: v if k == "carry" else value(k, v) for k, v in raw.items()}
            key = tuple(row[k] for k in FIELDS[:4])
            u, method = key[:2]
            require(
                all(type(row[k]) is int for k in ("article", "layer", *COUNTS)),
                "noninteger index or count",
            )
            require(key in missing, "duplicate or unexpected observation")
            missing.remove(key)
            native = original[u, "", method]
            require(
                all(row[k] == native[k] for k in OUTCOME) and row["tokens"] == 512,
                "different native score",
            )
            for p in PARTS:
                require(
                    row[p + "_energy"] > 0 and row[p + "_error"] >= 0,
                    "invalid squared norm",
                )
            changed, gap, steps = (row[k] for k in COUNTS)
            require(
                0 <= steps <= 512
                and 2 * steps <= changed <= 32 * steps
                and changed <= 2 * gap <= min(48 * changed, 646 * steps),
                "infeasible rank counts",
            )
            if method == "branch16x8":
                require(changed == 0, "fixed quotas diverged")
            rows[key] = row
    require(not missing, "missing observations")
    for u, method, layer in product(ids, METHODS, LAYERS):
        group = {k: rows[u, method, layer, k] for k in CARRY}
        for p in PARTS:
            require(
                len({r[p + "_energy"] for r in group.values()}) == 1,
                "different reference trajectory",
            )
        # The core update never depends on the residual. With fixed quotas
        # the converse also holds, since the read cannot affect allocation.
        for a, b in (("neither", "residual"), ("core", "both")):
            require(
                group[a]["core_error"] == group[b]["core_error"],
                "inconsistent core trajectory",
            )
        if method == "branch16x8":
            for a, b in (("neither", "core"), ("residual", "both")):
                require(
                    group[a]["residual_error"] == group[b]["residual_error"],
                    "inconsistent fixed residual",
                )
    return list(rows.values())


def aggregate(rows):
    def total(k):
        return math.fsum(r[k] for r in rows)

    steps = sum(r["tokens"] for r in rows)
    return {
        "steps": steps,
        "head_counts": steps * 32,
        **{k: sum(r[k] for r in rows) for k in COUNTS},
        "relative_l2": {
            p: math.sqrt(total(p + "_error") / total(p + "_energy")) for p in PARTS
        },
    }


def analyze(directory, books):
    rows = checked(directory, books)

    def by_carry(method, carry):
        group = [r for r in rows if r["method"] == method and r["carry"] == carry]
        return {
            "pooled": aggregate(group),
            "layers": {
                str(i): aggregate([r for r in group if r["layer"] == i]) for i in LAYERS
            },
        }

    return {m: {k: by_carry(m, k) for k in CARRY} for m in METHODS}


def records(directory, books):
    return {
        "inputs": {
            k: {"repository": ASSETS[k][0], "revision": ASSETS[k][1]}
            for k in ("rwkv", "pg", "wiki")
        },
        "reference": {
            k: digest(books / k) for k in ("pivot_pg.csv", "pivot_replica.csv")
        },
        "evidence": {k: digest(directory / k) for k in ("carry.csv", "summary.json")},
    }


def verify(directory, books, data=None, *, history=False):
    manifest = json.loads((directory / "manifest.json").read_text())
    revision = manifest.pop("measurement_revision")
    fits = manifest.pop("fits")
    require(set(fits) == set(FITS), "different fit inventory")
    for item in (revision, *fits.values()):
        require(re.fullmatch("[0-9a-f]{64}", item), "invalid revision or fit digest")
    compare(manifest, records(directory, books), "manifest")
    if history:
        root = Path(__file__).resolve().parents[1]
        # Compare with the source that accompanied the published table.
        # The optional ordered projection was added after this replay.
        path = "results/numerics/manifest.json"
        release = subprocess.check_output(
            ["git", "log", "-1", "--diff-filter=A", "--format=%H", "HEAD", "--", path],
            cwd=root,
            text=True,
        ).strip()
        require(re.fullmatch("[0-9a-f]{64}", release), "missing release")
        archived = subprocess.check_output(
            ["git", "show", release + ":" + path], cwd=root
        )
        require(
            archived == (directory / "manifest.json").read_bytes(),
            "different published manifest",
        )
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", revision, release],
            cwd=root,
            check=True,
        )
        sources = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", revision, "--", "cpp", "wigra"],
            cwd=root,
            text=True,
        ).splitlines()
        require(
            "wigra/rwkv.py" in sources and "cpp/native.cpp" in sources,
            "missing sources",
        )
        subprocess.run(
            [
                "git",
                "diff",
                "--exit-code",
                "--quiet",
                revision,
                release,
                "--",
                *sources,
                "bench/carry.py",
                "bench/corpus.py",
                "bench/recurrent.py",
                "bench/replica.py",
                "bench/costs.py",
                "setup.py",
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
    print("Verified all four replay conditions against the original native scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--books", type=Path, help="directory containing both PG-19 reference tables"
    )
    parser.add_argument(
        "--output", type=Path, help="analyze a new run instead of checking a release"
    )
    parser.add_argument("--data", type=Path, help="verify the fitted arrays")
    parser.add_argument(
        "--history", action="store_true", help="verify measurement code in a full clone"
    )
    args = parser.parse_args()
    books = args.books or args.directory.parent
    if args.output:
        if args.history or args.data:
            parser.error("use --history and --data only for existing releases")
        result = analyze(args.directory, books)
        with args.output.open("x") as f:
            json.dump(result, f, allow_nan=False, sort_keys=True, indent=2)
            f.write("\n")
    else:
        verify(args.directory, books, args.data, history=args.history)
