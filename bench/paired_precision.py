"""Numerical sensitivity of paired reads on the same 512 replacement tasks."""

import argparse
import json
import math
import re
import subprocess
from pathlib import Path

from . import paired_depth as study
from .archive import checksum, compare
from .assets import digest
from .evidence import require
from .loop_report import allocation, check_changes, check_responses, table
from .loop_tasks import LENGTH
from .paired_limits import selection

# Each comparison names a source of cache contents and whether to use hooks.
# The original study supplies ("original", False).
CELLS = {
    "hooks": ("original", True),
    "numpy": ("numpy", False),
    "both": ("numpy", True),
    "indices": ("indices", False),
}
DISTANCES = [
    f"{side}_{metric}"
    for side in ("key", "value")
    for metric in ("codes", "substitutions", "changes", "index_effect", "remaining")
]
PREFIXES = [
    "unit",
    "codec",
    "ranks",
    "bitplanes",
    "global_bytes",
    "transfers",
    "support_changes",
    *DISTANCES,
]
SCORES = [
    "unit",
    "stage",
    "codec",
    "path",
    "task",
    "tokens",
    "matched",
    "answers",
    "obsolete",
    "nll_sum",
]


def read(directory, base, papers):
    """Check the crossed design against the original, paired by paper and question."""
    original = study.read(base / "pairs.csv", papers)
    expected = {(i, c) for i in papers for c in study.DESIGN}
    prefixes = {}
    for r in table(directory / "prefixes.csv", PREFIXES):
        key = i, c = r["unit"], r["codec"]
        require(key in expected, "duplicate or unexpected prefix")
        expected.remove(key)
        before = allocation(original[i, c + "_stock", "file"])
        rank, planes, _, _, size = allocation(dict(r, moved=0, flips=0))
        after = (rank, planes, r["transfers"], r["support_changes"], size)
        check_changes(after, before)
        # The first four rows are protected by both directional encoders.
        limit = 3 * 512 * (LENGTH - (0 if c == "kivi32" else 4))
        shared = 0
        for side, name in enumerate(("key", "value")):
            codes = r[name + "_codes"]
            substitutions = r[name + "_substitutions"]
            # A comparison is possible only on a common direction at the same width.
            matched = sum(
                min(a, b)
                for a, b in zip(rank[side::2], before[0][side::2], strict=True)
            )
            require(
                codes % LENGTH == 0 and substitutions <= codes <= LENGTH * matched,
                "code count",
            )
            shared += codes // LENGTH
            direct, first, last = (
                r[name + "_" + k] for k in ("changes", "index_effect", "remaining")
            )
            require(
                max(direct, first, last) <= limit
                and abs(first - last) <= direct <= first + last,
                "invalid distances between decoded prefixes",
            )
            require(
                substitutions or first == 0, "unexplained change to an index control"
            )
        union = (sum(rank) + sum(before[0]) + r["support_changes"]) // 2
        require(
            r["support_changes"] <= union - shared <= 2 * r["transfers"],
            "common precision",
        )
        prefixes[key] = r
    require(not expected, "missing prefix")

    left = {s: set(original) for s in CELLS}
    rows = {s: {} for s in CELLS}
    for r in table(directory / "scores.csv", SCORES):
        stage = r["stage"]
        key = r["unit"], r["codec"] + "_" + r["path"], r["task"]
        require(stage in left and key in left[stage], "duplicate or unexpected score")
        left[stage].remove(key)
        check_responses(r, True)
        rows[stage][key] = r
    require(not any(left.values()), "incomplete scores")
    for key, r in original.items():
        p = prefixes[r["unit"], r["codec"]]
        comparisons = [
            ("changes", "original", "numpy"),
            ("changes", "hooks", "both"),
            ("index_effect", "original", "indices"),
            ("remaining", "indices", "numpy"),
        ]
        for metric, x, y in comparisons:
            if not (p["key_" + metric] or p["value_" + metric]):
                first = r if x == "original" else rows[x][key]
                second = rows[y][key]
                require(
                    all(
                        first[k] == second[k]
                        for k in ("answers", "obsolete", "nll_sum")
                    ),
                    "identical decoded prefixes gave different scores",
                )
    return prefixes, {"original": original, **rows}


def encoding(prefixes, original, papers, codec):
    group = [prefixes[u, codec] for u in papers]
    result = {
        "identical_prefixes": sum(
            not (r["key_changes"] or r["value_changes"]) for r in group
        ),
        "elements_per_side": len(papers) * LENGTH * 3 * 512,
        **{k: sum(r[k] for r in group) for k in DISTANCES},
    }
    if codec != "kivi32":

        def identical(r):
            a = original[r["unit"], codec + "_stock", "file"]
            return (r["ranks"], r["bitplanes"]) == (a["ranks"], a["bitplanes"])

        result.update(
            identical_totals=sum(map(identical, group)),
            identical_precision=sum(r["transfers"] == 0 for r in group),
            identical_indices=sum(
                not (r["key_substitutions"] or r["value_substitutions"]) for r in group
            ),
            transfers=sum(r["transfers"] for r in group),
            support_changes=sum(r["support_changes"] for r in group),
        )
    return result


def changes(a, b):
    """Count changed hit and stale indicators. Two different errors may coincide."""

    def flips(x, y, field):
        return (int(x[field], 2) ^ int(y[field], 2)).bit_count()

    def aggregate(keys):
        pairs = [(a[k], b[k]) for k in keys]
        gained = sum(
            (int(t["answers"], 2) & ~int(s["answers"], 2)).bit_count() for s, t in pairs
        )
        delta = [t["nll_sum"] - s["nll_sum"] for s, t in pairs]
        n = 8 * len(keys)
        return {
            "lookups": n,
            "hit_changes": sum(flips(s, t, "answers") for s, t in pairs),
            "gained": gained,
            "stale_changes": sum(flips(s, t, "obsolete") for s, t in pairs),
            "mean_absolute_group_nll_change": math.fsum(abs(x) for x in delta) / n,
            "groups_with_loss_changes": sum(x != 0 for x in delta),
        }

    return {
        "all": aggregate(a),
        **{
            m + "_" + t: aggregate([k for k in a if k[1:] == (m, t)])
            for m in study.NAMES
            for t in ("bin", "file")
        },
    }


def analyze(directory, base):
    papers = study.units()
    prefixes, rows = read(directory, base, papers)
    return {
        "encoding": {
            c: encoding(prefixes, rows["original"], papers, c) for c in study.DESIGN
        },
        "changes": {
            a + "_to_" + b: changes(rows[a], rows[b])
            for a, b in [
                ("original", "hooks"),
                ("original", "numpy"),
                ("original", "both"),
                ("numpy", "both"),
                ("hooks", "both"),
                ("original", "indices"),
                ("indices", "numpy"),
            ]
        },
        "cells": {
            s: {
                **study.analysis(rows[s], papers),
                "selection": selection(rows[s], papers, 9),
            }
            for s in CELLS
        },
    }


def records(directory, base):
    return {
        "protocol": {
            "cells": {key: {"encoder": c, "hooks": h} for key, (c, h) in CELLS.items()},
            "reference": study.records(base),
            "swaps": 9,
        },
        "fits": json.loads((base / "manifest.json").read_text())["fits"],
        "evidence": {
            name: digest(directory / name)
            for name in ("prefixes.csv", "scores.csv", "summary.json")
        },
    }


def verify(directory, base, data=None, *, history=False):
    doc = json.loads((directory / "manifest.json").read_text())
    source = doc.pop("measurement_revision")
    require(re.fullmatch("[0-9a-f]{64}", source), "invalid measurement revision")
    compare(records(directory, base), doc, "manifest")
    require(set(doc["fits"]) == set(study.FITS), "unexpected calibration files")
    for k, v in doc["fits"].items():
        require(re.fullmatch("[0-9a-f]{64}", v), "invalid fit digest")
        if data:
            require(checksum(data / k) == v, "different " + k)
    if history:
        root = Path(__file__).resolve().parents[1]
        modules = (
            "precision_eval",
            "paired_precision",
            "paired_depth",
            "paired_limits",
            "loop_replica",
            "bolt_replica",
            "loop_eval",
            "loop_cost",
            "loop_tasks",
            "bolt_eval",
            "benefit",
            "benefit_eval",
            "loop_report",
            "inference",
        )
        files = ["wigra", "cpp", *(f"bench/{name}.py" for name in modules)]
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", source, "HEAD"], cwd=root, check=True
        )
        subprocess.run(
            ["git", "diff", "--quiet", source, "HEAD", "--", *files],
            cwd=root,
            check=True,
        )
    result = json.loads(json.dumps(analyze(directory, base), allow_nan=False))
    compare(result, json.loads((directory / "summary.json").read_text()))
    print("Verified the crossed implementations and index substitution.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--base", type=Path, default=Path("results/paired"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output", type=Path)
    action.add_argument("--history", action="store_true")
    args = parser.parse_args()
    if args.output:
        result = analyze(args.directory, args.base)
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    else:
        verify(args.directory, args.base, history=args.history)
