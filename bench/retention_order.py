"""Select service controls and generate paired, order-balanced requests."""

import csv
from statistics import median

import numpy as np

from bench.retention_stats import SEED, endpoints

STEPS = 16
REPEATS = 8
THREADS = 4
MAX_RATIO = 1.05
TICKS = tuple(f"step_{i + 1}_ns" for i in range(STEPS))
PHASES = ("reset_ns", "prefill_ns", "encoding_ns", "cursor_ns")
STORAGE = ("state", "common", "workspace", "tables", "weights", "weight_storage")
RSS = ("initial_rss", "carried_rss", "final_rss", "peak_rss")
COLUMNS = (
    "model",
    "task",
    "index",
    "unit",
    "order",
    "method",
    "threads",
    "prefix",
    "branches",
    "service_ns",
    *PHASES,
    *TICKS,
    *STORAGE,
    *RSS,
)


def controls(plan, task, records):
    """Choose each winner among eligible controls, with alphabetical ties."""
    keys = {"text": ("kl",), "records": ("changed", "overall")}[task]
    values = {name: endpoints(records[name]) for name in plan.controls}

    def winner(key):
        sign = 1 if key == "kl" else -1
        return min(values, key=lambda m: (sign * values[m][key].mean(), m))

    return tuple(sorted({winner(k) for k in keys}))


def requests(plan, task, names):
    """Use one new permutation per pair of documents."""
    stream = {"rwkv": 1, "bolt": 2}[plan.model]
    t = {"text": 0, "records": 1}[task]
    rng = np.random.default_rng([SEED, stream, t])
    labels = sorted(["dense", plan.candidate, *names])
    if (
        not 1 <= len(names) <= 1 + t
        or len(set(labels)) != len(labels)
        or any(m not in plan.controls for m in names)
    ):
        raise ValueError("incorrect timing controls")
    for i in range(REPEATS):
        if i % 2 == 0:
            order = rng.permutation(labels).tolist()
        else:
            order.reverse()
        for j, name in enumerate(order):
            yield i, j, name


def dimensions(model, task):
    if model == "rwkv":
        return (496 if task == "text" else 512), 1
    return (1024, 1) if task == "text" else (2048, 8)


def parse(path):
    with path.open(newline="") as stream:
        read = csv.reader(stream, strict=True)
        if tuple(next(read, ())) != COLUMNS:
            raise ValueError("unexpected timing fields")
        for values in read:
            row = dict(zip(COLUMNS, values, strict=True))
            for k, x in row.items():
                if k not in ("model", "task", "method"):
                    if not x.isascii() or not x.isdecimal() or str(int(x)) != x:
                        raise ValueError("invalid count")
                    row[k] = int(x)
            yield row


def validate(plan, task, records, path):
    names = controls(plan, task, records)
    storage = {}
    by_method = {}
    length, branches = dimensions(plan.model, task)
    for row, (i, j, name) in zip(parse(path), requests(plan, task, names), strict=True):
        ref = records[name][task][i]
        check = (plan.model, task, i, ref["unit"], j, name, THREADS, length, branches)
        if tuple(row[k] for k in COLUMNS[:9]) != check:
            raise ValueError("timing sequence or workload mismatch")
        ns = sum(row[k] for k in (*PHASES, *TICKS))
        if (
            ns != row["service_ns"]
            or min(row[k] for k in ("prefill_ns", *TICKS, *RSS)) <= 0
        ):
            raise ValueError("inconsistent service clock")
        if (
            max(row[k] for k in RSS) != row["peak_rss"]
            or row["weight_storage"] < 1
            or any(row[k] % 1024 for k in RSS)
            or (i and row["peak_rss"] < by_method[name][-1]["peak_rss"])
        ):
            raise ValueError("inconsistent memory measurement")
        if plan.model == "rwkv":
            if row["reset_ns"] == 0 or row["encoding_ns"] + row["cursor_ns"] > 0:
                raise ValueError("unexpected recurrent phases")
            if row["state"] != ref["state"] or row["common"] != ref["common"]:
                raise ValueError("different recurrent state")
        else:
            if row["reset_ns"] or not row["encoding_ns"] or not row["cursor_ns"]:
                raise ValueError("unexpected prefix phases")
            if row["common"] != 4 * (
                12 * 511 * 256 + STEPS * branches * (12 * 256 + 3 * 512)
            ):
                raise ValueError("incorrect retained branch size")
            if (name == "dense" and row["state"] != length * 6144) or (
                name != "dense" and not 0 < row["state"] <= 1200 * length
            ):
                raise ValueError("invalid global state")
        fixed = tuple(row[k] for k in STORAGE[1:]) + (row["initial_rss"],)
        if fixed != storage.setdefault(name, fixed):
            raise ValueError("changed deployment configuration")
        by_method.setdefault(name, []).append(row)
    if len({v[3:5] for v in storage.values()}) != 1:
        raise ValueError("different model sizes")
    return by_method


def describe(plan, task, records, path):
    rows = validate(plan, task, records, path)
    names = controls(plan, task, records)
    methods = {}
    for name, group in rows.items():
        values = np.array([[r[t] for t in TICKS] for r in group])
        methods[name] = {
            "median_service_ns": median(r["service_ns"] for r in group),
            "median_step_ns": float(np.median(values)),
            "p95_step_ns": float(np.quantile(values, 0.95)),
            "median_phases_ns": {k: median(r[k] for r in group) for k in PHASES},
            "max_bytes": {k: max(r[k] for r in group) for k in (*STORAGE, *RSS)},
            "max_retained": max(r["state"] + r["common"] for r in group),
        }
    ratios = {}
    for name in names:
        paired = [
            x["service_ns"] / y["service_ns"]
            for x, y in zip(rows[plan.candidate], rows[name], strict=True)
        ]
        ratios[name] = {"ratios": paired, "median": median(paired)}
    return {
        "methods": methods,
        "paired": ratios,
        "ceiling": MAX_RATIO,
        "passed": all(v["median"] <= MAX_RATIO for v in ratios.values()),
    }
