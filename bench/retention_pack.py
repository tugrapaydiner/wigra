"""Assemble disjoint runs into a canonical and self-checking C4 evidence set."""

import argparse
import csv
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.retention_archive import PACKAGES, inputs, sources, table_hashes, verify
from bench.retention_design import COLUMNS, PLANS, QUALITY, REFERENCE, REPLICATE
from bench.retention_order import COLUMNS as TIMES
from bench.retention_order import THREADS, parse
from bench.retention_report import DETAILS, details, report
from bench.retention_rows import collect, read, require
from bench.retention_stats import COUNTS


def write_table(path, fields, rows):
    with path.open("x", encoding="ascii", newline="") as output:
        writer = csv.DictWriter(output, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def combine(folder, model, files, *, replica=False):
    """Keep integer and round-trippable float values, independent of run order."""
    plan = PLANS[model]
    if replica:
        name = "replica"
        methods = ("dense", plan.candidate, REFERENCE[plan.model])
        data = collect(plan.model, methods, files, REPLICATE, replica=True)
    else:
        name = "scores"
        data = read(plan, files)
    order = {
        r["unit"]: (j, r["index"])
        for j, task in enumerate(COUNTS)
        for r in data["dense"][task]
    }
    raw = (
        data[method][task][index]
        for task in COUNTS
        for index in range(len(data["dense"][task]))
        for method in sorted(data)
    )
    write_table(folder / f"{name}.csv", COLUMNS, raw)

    def companion(table, dest, keys):
        observations = []
        for f in files:
            file = f.with_suffix(f".{table}.csv")
            if file.exists():
                observations.extend(details(file, table))
        require(observations, f"no {table} rows")
        for row in observations:
            require(row["unit"] in order, "unpaired detail")
        observations.sort(key=lambda r: (order[r["unit"]], *(r[k] for k in keys)))
        write_table(folder / dest, DETAILS[table][0], observations)

    if model == "bolt":
        dest = "replica_allocation.csv" if replica else "allocation.csv"
        companion("allocation", dest, ("method", "layer", "part"))
        if not replica:
            companion("forecasts", "forecasts.csv", ("layer", "key", "value"))
    elif replica:
        companion("cuts", "cuts.csv", ("layer", "position"))


def runtime(cpu, compiler):
    return {
        "architecture": platform.machine(),
        "cpu": cpu,
        "compiler": compiler,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in PACKAGES},
        "quality_threads": 1,
        "service_threads": THREADS,
    }


def write_json(path, obj):
    with path.open("x", encoding="ascii") as out:
        json.dump(obj, out, sort_keys=True, allow_nan=False, indent=2)
        out.write("\n")


def assemble(folder, model, native, replica, text_time, records_time):
    combine(folder, model, native)
    combine(folder, model, replica, replica=True)
    for task, path in (("text", text_time), ("records", records_time)):
        write_table(folder / f"{task}_time.csv", TIMES, parse(path))
    write_json(folder / "summary.json", report(folder, model))


def pack(args):
    model = args.model
    dest = args.out
    require(not dest.exists(), "output directory already exists")
    with TemporaryDirectory(dir=dest.parent) as directory:
        folder = Path(directory)
        assemble(
            folder, model, args.native, args.replica, args.text_time, args.records_time
        )
        revision = subprocess.check_output(
            [
                "git",
                "rev-parse",
                "--verify",
                "--end-of-options",
                args.service + "^{commit}",
            ],
            text=True,
        ).strip()
        spec = {
            "schema": "wigra.c4.v1",
            "model": model,
            "quality_revision": QUALITY[model],
            "service_revision": revision,
            "runtime": runtime(args.cpu, args.compiler),
            "sources": sources(),
            "fits": inputs(args.data, model),
            "evidence": table_hashes(folder, model),
        }
        write_json(folder / "manifest.json", spec)
        verdict = verify(folder, model, history=True)
        require(not dest.exists(), "destination appeared during assembly")
        folder.rename(dest)
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(PLANS))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--native", nargs="+", type=Path, required=True)
    parser.add_argument("--replica", nargs="+", type=Path, required=True)
    parser.add_argument("--text-time", type=Path, required=True)
    parser.add_argument("--records-time", type=Path, required=True)
    parser.add_argument("--service", required=True, help="revision for the timing runs")
    parser.add_argument("--cpu", required=True, help="public processor family")
    parser.add_argument("--compiler", required=True, help="native compiler and version")
    print(json.dumps(pack(parser.parse_args()), sort_keys=True, allow_nan=False))
