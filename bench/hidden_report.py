"""Certify the finite hidden-read games on a fixed Bolt audit sample."""

import argparse
import csv
import math
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np

from bench.archive import compare
from bench.assets import digest
from bench.price_oracle import Certificate, Library, Mixture
from bench.retention_archive import read_json
from bench.retention_archive import verify as verify_bolt
from bench.retention_cost import SCALED, SOURCES
from bench.retention_design import PLANS, REPLICATE
from bench.retention_diagnostics import exhaustive
from bench.retention_pack import write_json, write_table
from bench.retention_report import details
from bench.retention_rows import read, require

COLUMNS = (
    "task",
    "index",
    "unit",
    "read",
    "layer",
    "key",
    "value",
    "key_planes",
    "value_planes",
    "error",
    "energy",
)
READS = 8


def observations(files):
    for path in files:
        with path.open(newline="") as stream:
            rows = csv.reader(stream, strict=True)
            require(tuple(next(rows, ())) == COLUMNS, "wrong read columns")
            seen = False
            for line in rows:
                row = dict(zip(COLUMNS, line, strict=True))
                for field, raw in row.items():
                    if field in ("error", "energy"):
                        x = float(raw)
                        require(math.isfinite(x) and x >= 0, "invalid read observation")
                        row[field] = x
                    elif field not in ("key", "value", "task"):
                        require(
                            raw.isascii() and raw.isdecimal() and str(int(raw)) == raw,
                            "invalid read index or count",
                        )
                        row[field] = int(raw)
                yield row
                seen = True
            require(seen, "empty read table")


def arrays(task, index, unit, raw, allocations, forecasts):
    """Match rates and sum each of 75 losses back to the original audit."""
    n = 1024 if task == "text" else 2048
    capacity = (1200 * n - 6 * (13 * 512 + 2 * n)) // (n // 8)
    require(len(raw) == READS * 75 and len(forecasts) == 75, "missing observations")
    bits = {
        (r["layer"], int(r["part"] == "value"), r["method"]): r["planes"]
        for r in allocations
        if r["method"] in SCALED
    }
    planes = np.array(
        [[[bits[s, j, m] for m in SCALED] for j in (0, 1)] for s in SOURCES]
    )
    require(np.all(planes.sum((0, 1)) == capacity), "different plane cap")
    library = Library(planes, capacity)
    labels = {name: i for i, name in enumerate(SCALED)}
    costs = np.full((READS, 3, 5, 5), np.nan)
    energy = {}
    for r in raw:
        i, s = r["read"], r["layer"]
        k, v = r["key"], r["value"]
        require(
            (r["task"], r["index"], r["unit"]) == (task, index, unit)
            and 0 <= i < READS
            and s in SOURCES
            and k in labels
            and v in labels,
            "unknown read or field",
        )
        require(
            (r["key_planes"], r["value_planes"]) == (bits[s, 0, k], bits[s, 1, v]),
            "different field rates",
        )
        slot = i, SOURCES.index(s), labels[k], labels[v]
        require(math.isnan(costs[slot]), "repeated read")
        costs[slot] = r["error"]
        require(
            energy.setdefault((i, s), r["energy"]) == r["energy"] > 0,
            "different dense reference",
        )
    require(np.isfinite(costs).all(), "missing read")
    reference = {(r["layer"], r["key"], r["value"]): r for r in forecasts}
    for (s, k, v), r in reference.items():
        obs = costs[:, SOURCES.index(s), labels[k], labels[v]]
        power = math.fsum(energy[i, s] for i in range(READS))
        require(
            math.isclose(math.fsum(obs), r["read_error"], rel_tol=1e-12)
            and math.isclose(power, r["read_energy"], rel_tol=1e-12),
            "aggregate audit mismatch",
        )
    normalizer = sum(Fraction(x) for x in energy.values()) / READS
    best, count = exhaustive(reference, bits, capacity)
    require(count == len(library.actions), "feasibility count")
    paths = {name: [i] * 6 for name, i in labels.items()}
    for name, path in best.items():
        paths[name] = [labels[m] for s, k, v in path for m in (k, v)]
    # The cross table is additive up to rounding. Use one common anchor
    # so each price on a ray is exactly a sum of binary64 field prices.
    anchors = {}
    for metric in ("prediction", "distortion"):
        anchors[metric] = np.array(
            [
                [
                    reference[s, m, "balanced"][metric]
                    if j == 0
                    else reference[s, "balanced", m][metric]
                    for m in SCALED
                ]
                for s in SOURCES
                for j in (0, 1)
            ]
        )
    return library, costs, normalizer, paths, anchors


def certify(library, costs):
    combined = library.solve(costs)[0]
    separate = [library.solve(c[None])[0] for c in costs]
    mixed = library.randomized(costs)[0]
    return {
        "common": asdict(combined),
        "single": [asdict(c) for c in separate],
        "game": asdict(mixed),
    }


def evaluate(library, costs, normalizer, paths, anchors, cert):
    """Require the stated accuracy for every primal-dual pair, without an LP."""
    require(set(cert) == {"common", "single", "game"}, "unexpected certificate")
    common = library.verify(costs, Certificate(**cert["common"]))
    single = [
        library.verify(c[None], Certificate(**d))
        for c, d in zip(costs, cert["single"], strict=True)
    ]
    mixed = library.verify_mixture(costs, Mixture(**cert["game"]))
    pure = library.pure(costs)
    joint = library.joint(costs)
    span = common.spread
    require(
        mixed.spread == span
        and mixed.lower <= pure <= joint <= common.upper
        and max(s.lower for s in single) <= common.upper,
        "inconsistent oracle bounds",
    )
    values = {
        "spread": span,
        "mixed_lower": mixed.lower,
        "mixed_upper": mixed.upper,
        "pure": pure,
        "joint": joint,
        "common_lower": common.lower,
        "common_upper": common.upper,
        "single_max_lower": max(s.lower for s in single),
        "single_max_upper": max(s.upper for s in single),
    }
    for key, matrix in anchors.items():
        _, residual = library.ray(costs, matrix)
        require(common.lower <= residual <= span, "inconsistent price ray")
        values[key + "_ray"] = residual
    scores, den = library.totals(costs)
    minimum = scores.min(axis=1)
    values["clairvoyant_loss"] = Fraction(sum(minimum), den * READS)
    for name, path in paths.items():
        (a,) = np.flatnonzero((library.actions == path).all(axis=1))
        regret = scores[:, a] - minimum
        worst = Fraction(max(regret), den)
        require(pure <= worst <= span, "inconsistent regret")
        values[name + "_worst"] = worst
        values[name + "_mean"] = Fraction(sum(regret), den * READS)
    scaled = {k: float(x / normalizer) for k, x in values.items()}
    return {"feasible": len(library.actions), **scaled}


def study(bolt, folder, certificates=None):
    """Validate a complete audit. New certificates are produced only on request."""
    records = read(PLANS["bolt"], [bolt / "scores.csv"])
    documents = [
        (task, index, r["unit"])
        for task, count in REPLICATE.items()
        for index, r in enumerate(records["dense"][task][:count])
    ]
    ids = {unit for _, _, unit in documents}
    require(len(ids) == 32, "incomplete or repeated document sample")
    reads = {unit: [] for unit in ids}
    allocations = {unit: [] for unit in ids}
    forecasts = {unit: [] for unit in ids}
    for r in observations([folder / "reads.csv"]):
        require(r["unit"] in ids, "read outside sample")
        reads[r["unit"]].append(r)
    for r in details(bolt / "allocation.csv", "allocation"):
        if r["unit"] in ids:
            allocations[r["unit"]].append(r)
    for r in details(bolt / "forecasts.csv", "forecasts"):
        forecasts[r["unit"]].append(r)

    solving = certificates is None
    if solving:
        certificates = {}
    else:
        require(set(certificates) == {str(u) for u in ids}, "wrong certificate list")
    summaries = {task: [] for task in REPLICATE}
    for task, index, unit in documents:
        inputs = arrays(
            task, index, unit, reads[unit], allocations[unit], forecasts[unit]
        )
        if solving:
            certificates[str(unit)] = certify(*inputs[:2])
        values = evaluate(*inputs, certificates[str(unit)])
        summaries[task].append({"index": index, "unit": unit, **values})
    if solving:
        write_json(folder / "certificates.json", certificates)
    return {
        t: {
            "documents": rows,
            "means": {
                k: fmean(r[k] for r in rows)
                for k in rows[0]
                if k not in ("index", "unit")
            },
        }
        for t, rows in summaries.items()
    }


def manifest(bolt, folder):
    return {
        "schema": "wigra.hidden.v1",
        "bolt_manifest": digest(bolt / "manifest.json"),
        "files": {
            name: digest(folder / name)
            for name in ("reads.csv", "certificates.json", "summary.json")
        },
    }


def verify(bolt, folder):
    verify_bolt(bolt, "bolt")
    expected = manifest(bolt, folder)
    require(
        {p.name for p in folder.iterdir()} == {"manifest.json", *expected["files"]}
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "wrong hidden-read inventory",
    )
    require(expected == read_json(folder / "manifest.json"), "incorrect input hashes")
    result = study(bolt, folder, read_json(folder / "certificates.json"))
    compare(result, read_json(folder / "summary.json"))
    return result


def build(bolt, dest, files):
    require(not dest.exists(), "destination must be new")
    verify_bolt(bolt, "bolt")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        keys = ("task", "index", "read", "layer", "key", "value")
        data = sorted(observations(files), key=lambda r: tuple(r[k] for k in keys))
        write_table(folder / "reads.csv", COLUMNS, data)
        write_json(folder / "summary.json", study(bolt, folder))
        write_json(folder / "manifest.json", manifest(bolt, folder))
        verify(bolt, folder)
        require(not dest.exists(), "destination appeared during assembly")
        folder.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bolt", type=Path, help="complete Bolt evidence directory")
    p.add_argument("folder", type=Path)
    p.add_argument("--build", nargs="+", type=Path, metavar="READS")
    args = p.parse_args()
    if args.build:
        build(args.bolt, args.folder, args.build)
    else:
        verify(args.bolt, args.folder)
    print("Verified 32 documents, 19,200 observations and 320 certificates.")
