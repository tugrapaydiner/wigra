"""Validate a set of disjoint score files before computing paired effects."""

import csv
import hashlib
import math
import re
from itertools import chain

import numpy as np

from bench.corrections import schedule
from bench.retention_design import COLUMNS
from bench.retention_stats import COUNTS

# SHA-256 of the ordered little-endian int32 document indices in population.npz.
GROUPS = {
    "text": "bf26f6ca14ff317901053ea3eca496b942b4cf47ab82537e66e965c07a4f8a75",
    "records": "3e7b0777284f988759077dc6590fde78bd3d7ee0ebd609e0f4fe45ae6cf0bb7d",
}
FLOATS = ("nll", "kl", "kl_tail")
STRINGS = ("model", "task", "method", *(s for s in COLUMNS if s.endswith("_mask")))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(files):
    """Parse strictly, retaining leading zeros in record bit masks."""
    for path in files:
        with path.open(newline="") as f:
            reader = csv.reader(f, strict=True)
            require(tuple(next(reader, ())) == COLUMNS, "unexpected columns")
            count = 0
            for raw in reader:
                row = dict(zip(COLUMNS, raw, strict=True))
                for key, x in row.items():
                    if key in FLOATS:
                        row[key] = float(x)
                        require(math.isfinite(row[key]), "non-finite score")
                    elif key not in STRINGS:
                        require(re.fullmatch("0|[1-9][0-9]*", x), "invalid count")
                        row[key] = int(x)
                yield row
                count += 1
            require(count, "empty score file")


def metrics(r):
    text = r["task"] == "text"
    n = (512 if r["model"] == "rwkv" else 64) if text else 8
    require(r["tokens"] == n and r["correct"] <= n and r["agree"] <= n, "token count")
    require(
        r["nll"] >= 0
        and r["kl"] >= -1e-9
        and -1e-9 <= r["kl_tail"] <= 2 * r["kl"] + 2e-9,
        "invalid loss",
    )
    if r["method"] == "dense":
        require(r["kl"] == r["kl_tail"] == 0 and r["agree"] == n, "invalid teacher")
    names = ("changed", "unchanged", "stale", "restricted")
    masks = ("changed_mask", "hit_mask", "stale_mask", "restricted_mask")
    if text:
        require(not any(r[k] for k in chain(names, masks)), "probes in text sample")
        return
    require(all(re.fullmatch("[01]{8}", r[k]) for k in masks), "invalid probe outcome")
    changed, hit, stale, restricted = [int(r[k], 2) for k in masks]
    plan = schedule(r["unit"])
    expected = "".join("1" if plan.previous[i] >= 0 else "0" for i in plan.probes)
    require(r["changed_mask"] == expected, "different correction schedule")
    require(stale & (hit | ~changed) == 0, "inconsistent stale answer")
    counts = (
        (changed & hit).bit_count(),
        (~changed & hit).bit_count(),
        stale.bit_count(),
        restricted.bit_count(),
    )
    require(
        tuple(r[k] for k in names) == counts and hit.bit_count() == r["correct"],
        "inconsistent probe totals",
    )


def resources(r, replica=False):
    state, common, cost, read = (
        r[k] for k in ("state", "common", "products", "reconstruct")
    )
    require(state > 0 and common > 0, "missing state")
    dense = r["method"] == "dense"
    if r["model"] == "rwkv":
        require(common == 24 * 2 * 2048 * 4, "incorrect shift storage")
        require(
            read == r["transitions"] == r["comparisons"] == 0,
            "cache work on recurrent stream",
        )
        require(
            state == 24 * 32 * 64 * 64 * 4 if dense else state <= 24 * 73728,
            "recurrent storage",
        )
        require(
            cost == 0 if dense or replica else 0 < cost <= 2097152, "recurrent products"
        )
        return
    n = 1024 if r["task"] == "text" else 2048
    positions = 64 if r["task"] == "text" else 8 * 32
    shared = 4 * (12 * 511 * 256 + positions * (12 * 256 + 3 * 512))
    require(common == shared, "incorrect local or suffix storage")
    if dense:
        require(
            state == 3 * 2 * n * 512 * 2
            and cost == read == r["transitions"] == r["comparisons"] == 0,
            "dense cache",
        )
    elif replica:
        require(
            state <= 1200 * n
            and cost == read == r["transitions"] == r["comparisons"] == 0,
            "replica cache",
        )
    else:
        require(
            state <= 1200 * n
            and 0 < cost <= 16 * n * 512**2
            and 0 < read <= 7 * n * 512**2
            and r["comparisons"] <= r["transitions"] <= 15 * n * 512**2,
            "global cache budget",
        )


def collect(model, methods, files, counts, *, replica=False):
    """Assemble one row per method per document. Reject overlaps and gaps."""
    require(
        model in ("rwkv", "bolt") and "dense" in methods and set(counts) == set(COUNTS),
        "unknown design",
    )
    data = {name: {task: [None] * n for task, n in counts.items()} for name in methods}
    for r in rows(files):
        t, i, method = r["task"], r["index"], r["method"]
        require(
            r["model"] == model and t in counts and method in data and i < counts[t],
            "unexpected observation",
        )
        slot = data[method][t]
        require(slot[i] is None, "overlapping observations")
        metrics(r)
        resources(r, replica)
        slot[i] = r
    for task in counts:
        for group in zip(*(v[task] for v in data.values()), strict=True):
            require(None not in group, "incomplete experiment")
            dense = data["dense"][task][group[0]["index"]]
            for r in group:
                require(
                    r["unit"] == dense["unit"] and r["common"] == dense["common"],
                    "unpaired methods",
                )
                disagreement = r["tokens"] - r["agree"]
                require(
                    abs(r["correct"] - dense["correct"]) <= disagreement,
                    "inconsistent agreement",
                )
                if task == "records":
                    diffs = (int(r["hit_mask"], 2) ^ int(dense["hit_mask"], 2)) | (
                        int(r["stale_mask"], 2) ^ int(dense["stale_mask"], 2)
                    )
                    require(diffs.bit_count() <= disagreement, "inconsistent changes")
    return data


def read(plan, files):
    data = collect(plan.model, ("dense", plan.candidate, *plan.controls), files, COUNTS)
    for task, reference in data["dense"].items():
        units = np.array([r["unit"] for r in reference], dtype="<i4")
        require(
            hashlib.sha256(units.tobytes()).hexdigest() == GROUPS[task],
            "different population",
        )
    return data
