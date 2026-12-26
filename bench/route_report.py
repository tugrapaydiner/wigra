"""Recompute paired estimates for the fixed-budget depth selectors."""

import argparse
import csv
import json
import math
import re
import subprocess
from itertools import product
from pathlib import Path

import numpy as np

from .archive import checksum, compare
from .assets import ASSETS, digest
from .evidence import require
from .inference import assess_values, median_band
from .loop_cost import BRANCHES, QUERY, state_bytes
from .loop_report import check_responses, check_storage, number
from .route_cost import (
    CLOCK,
    METHODS,
    ROUTERS,
    TIMED,
    charge,
    check_split,
    orders,
    permutation,
    protocol,
)

COSTS = ["global_bytes", "state_bytes", *charge("stock")]
SCORES = [
    "unit",
    "method",
    "task",
    "tokens",
    "matched",
    "answers",
    "obsolete",
    "nll_sum",
    "extended",
    "different",
    *COSTS,
]
TIMES = ["trial", "order", "method", "ns", "threads", *COSTS]
FITS = ("transform.pt", "response.pt")
LABELS = ("bin", "file")


def read(path, fields):
    with path.open(newline="") as f:
        table = csv.DictReader(f, strict=True)
        require(table.fieldnames == fields, "unexpected columns")
        for r in table:
            require(None not in r and None not in r.values(), "ragged row")
            for k, v in r.items():
                if k in (
                    "method",
                    "task",
                    "answers",
                    "obsolete",
                    "extended",
                    "different",
                ):
                    continue
                if k == "nll_sum":
                    require(re.fullmatch("[0-9.eE+-]+", v), "invalid loss")
                    r[k] = float(v)
                else:
                    r[k] = number(v)
            size = r["global_bytes"]
            check_storage("guarded", size)
            require(
                r["state_bytes"] == state_bytes(size, BRANCHES, QUERY), "wrong state"
            )
            require(
                all(r[k] == v for k, v in charge(r["method"]).items()), "wrong budget"
            )
            yield r


def scores(path, units):
    remaining = set(product(units, METHODS, LABELS))
    rows, cache = {}, {}
    for r in read(path, SCORES):
        u, m, k = key = r["unit"], r["method"], r["task"]
        require(key in remaining, "duplicate or unexpected observation")
        remaining.remove(key)
        check_responses(r, True)
        for v in ("different", "extended"):
            require(re.fullmatch("[01]{8}", r[v]), "invalid routing mask")
        n = {"stock": 0, "cycle": 8}.get(m, 4)
        require(r["extended"].count("1") == n, "different number of extra passes")
        if m not in ROUTERS:
            require("1" not in r["different"], "fixed path discrepancy")
        if m == "lottery":
            start = 8 * LABELS.index(k)
            order = permutation(u)[start : start + 4]
            require(
                r["extended"]
                == "".join(str(int(i in order)) for i in range(start, start + 8)),
                "wrong random subset",
            )
        require(
            cache.setdefault(u, r["global_bytes"]) == r["global_bytes"],
            "different cache",
        )
        rows[key] = r
    require(not remaining, "incomplete routing experiment")
    for u, m, k in product(units, ROUTERS, LABELS):
        r = rows[u, m, k]
        for i, bit in enumerate(r["extended"]):
            if r["different"][i] == "0":
                fixed = rows[u, "cycle" if bit == "1" else "stock", k]
                require(
                    all(r[z][i] == fixed[z][i] for z in ("answers", "obsolete")),
                    "inconsistent routed answer",
                )
    return rows


def outcomes(rows, units, task):
    def aggregate(m):
        group = [rows[u, m, task] for u in units]
        count = sum(r["tokens"] for r in group)
        return {
            "questions": count,
            "correct": sum(r["matched"] for r in group),
            "latest": sum(r["answers"][:4].count("1") for r in group),
            "stale": sum(r["obsolete"].count("1") for r in group),
            "nll": math.fsum(r["nll_sum"] for r in group) / count,
            "different": sum(r["different"].count("1") for r in group),
            "vs_fisher": sum(
                (
                    int(r["extended"], 2)
                    ^ int(rows[r["unit"], "fisher", task]["extended"], 2)
                ).bit_count()
                for r in group
            ),
        }

    # Fixed counterfactuals, ignoring any effect from regrouping BF16 rows.
    best = only_short = only_long = 0
    for u in units:
        a, b = (rows[u, m, task] for m in ("stock", "cycle"))
        diff = [
            int(y) - int(x) for x, y in zip(a["answers"], b["answers"], strict=True)
        ]
        only_long += diff.count(1)
        only_short += diff.count(-1)
        best += a["matched"] + sum(sorted(diff, reverse=True)[:4])
    methods = {m: aggregate(m) for m in METHODS}
    return {
        "methods": methods,
        "only_short": only_short,
        "only_long": only_long,
        "hindsight": best,
        "uniform": (methods["stock"]["correct"] + methods["cycle"]["correct"]) / 2,
    }


def quality(path):
    plan = protocol()
    units = plan["papers"]
    rows = scores(path, units)
    result = {
        "outcomes": {k: outcomes(rows, units, k) for k in LABELS},
        "primary": {},
        "max_state_bytes": max(r["state_bytes"] for r in rows.values()),
    }
    for key, rule in plan["primary"].items():
        names = [rule["method"], *rule["controls"]]
        k = rule["task"]
        field = "matched" if rule["metric"] == "recall" else "nll_sum"
        x = np.array([[rows[u, m, k][field] / 8 for m in names] for u in units])
        result["primary"][key] = assess_values(plan, key, x)
    return result


def timing(path):
    remaining = {
        (trial, j, m) for trial, order in orders() if trial for j, m in enumerate(order)
    }
    data = {}
    sizes = set()
    for r in read(path, TIMES):
        t, j, m = r["trial"], r["order"], r["method"]
        require((t, j, m) in remaining, "different timing order")
        remaining.remove((t, j, m))
        require(r["threads"] == CLOCK["threads"] and r["ns"] > 0, "invalid clock")
        sizes.add(r["state_bytes"])
        data[t, m] = r["ns"]
    require(not remaining and len(sizes) == 1, "unpaired timing observations")
    values = {
        m: np.array([data[t, m] for t in range(1, CLOCK["rounds"] + 1)]) for m in TIMED
    }

    def ratio(m):
        x = values["fisher"] / values[m]
        return {
            "median": float(np.median(x)),
            "interval_95": median_band(x, 0.025).tolist(),
        }

    return {
        m: {"answer_ns": int(np.median(v)), "fisher_to_method": ratio(m)}
        for m, v in values.items()
    }


def analyze(directory):
    return {
        **quality(directory / "routing.csv"),
        "timing": timing(directory / "timing.csv"),
    }


def records(directory):
    return {
        "protocol": protocol(),
        "inputs": {
            key: {"repository": ASSETS[key][0], "revision": ASSETS[key][1]}
            for key in ("bolt", "papers", "wiki")
        },
        "evidence": {
            name: digest(directory / name)
            for name in ("routing.csv", "timing.csv", "summary.json")
        },
    }


def verify(directory, data=None, *, history=False):
    m = json.loads((directory / "manifest.json").read_text())
    revision = m.pop("measurement_revision")
    fits = m.pop("fits")
    require(set(fits) == set(FITS), "wrong calibration inventory")
    for value in (revision, *fits.values()):
        require(re.fullmatch("[0-9a-f]{64}", value), "invalid revision or digest")
    compare(m, records(directory), "manifest")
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
                "wigra",
                "bench/route_cost.py",
                "bench/route_eval.py",
                "bench/loop_cost.py",
                "bench/loop_eval.py",
                "bench/loop_tasks.py",
                "bench/bolt_eval.py",
            ],
            cwd=root,
            check=True,
        )
    if data:
        check_split(data)
        for f in FITS:
            require(checksum(data / f) == fits[f], "different " + f)
    saved = json.loads((directory / "summary.json").read_text())
    compare(json.loads(json.dumps(analyze(directory), allow_nan=False)), saved)
    print("Verified depth selection, per-batch budgets and paired estimates.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--history", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.output:
        if a.history or a.data:
            p.error("use --history or --data only with existing releases")
        result = analyze(a.directory)
        with a.output.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2, sort_keys=True)
            f.write("\n")
    else:
        verify(a.directory, a.data, history=a.history)
