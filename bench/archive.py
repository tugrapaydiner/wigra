"""Check the published evidence and optionally the locally fitted arrays."""

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

from .assets import ASSETS, digest
from .evidence import require
from .report import analyze
from .suite import (
    PROTOCOL,
    allocation_protocol,
    catalog,
    load_protocol,
    paper_protocol,
    pivot_protocol,
    protocol,
    routing_protocol,
    shape_protocol,
)

FITS = (
    "calibration.npz",
    "forecast.npz",
    "quotas.npz",
    "quotas-8-compact.npz",
    "quotas-16-compact.npz",
    "quotas-24-compact.npz",
    "quotas-16-compactx8.npz",
    "stepquant.npz",
    "transform.pt",
    "response.pt",
    "cobra.pt",
)


def checksum(path):
    """Hash named numeric contents independent of archive times and strides."""

    def leaves(obj, keys):
        if isinstance(obj, dict):
            for key in sorted(obj):
                yield from leaves(obj[key], [*keys, key])
        else:
            a = np.asarray(obj)
            require(a.dtype.kind in "fiub", "expected numeric calibration")
            yield json.dumps([keys, a.shape, a.dtype.str]).encode("ascii"), a

    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            obj = dict(f)
    else:
        import torch

        obj = torch.load(path, weights_only=True, map_location="cpu")
    h = hashlib.sha256()
    for description, array in leaves(obj, []):
        h.update(len(description).to_bytes(8, "big"))
        h.update(description)
        h.update(array.tobytes(order="C"))
    return h.hexdigest()


def suites(scope):
    if scope == "primary_quality":
        return list(protocol()["primary"])
    if scope == "primary_and_replay":
        return [*protocol()["primary"], "forecast", "replay", "pricing", "stability"]
    if scope == "through_pg19":
        return [
            name
            for name in catalog()
            if not name.startswith(("paper_", "time_", "memory_"))
        ]
    require(scope == "all", "unknown evidence scope")
    return list(catalog())


def records(directory, scope="all"):
    names = suites(scope)
    plans = {
        "settings": catalog(),
        "rotations": pivot_protocol(),
        "cache": shape_protocol(),
        "allocation": allocation_protocol(),
        "load_replication": load_protocol(),
        "papers": paper_protocol(),
        "routing": routing_protocol(),
    }
    return {
        "scope": scope,
        "protocol": digest(PROTOCOL),
        "plan": hashlib.sha256(json.dumps(plans, sort_keys=True).encode()).hexdigest(),
        "inputs": {
            key: {"repository": repo, "revision": revision}
            for key, (repo, revision, _, _) in ASSETS.items()
        },
        "evidence": {
            file: digest(directory / file)
            for file in [*(name + ".csv" for name in names), "summary.json"]
        },
    }


def compare(actual, expected, key="summary"):
    """Allow last-place differences when reproducing statistical calculations."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), key)
        for k, v in expected.items():
            compare(actual[k], v, key + "." + k)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), key)
        for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
            compare(x, y, f"{key}[{i}]")
    elif isinstance(expected, float):
        require(
            isinstance(actual, float)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
            key,
        )
    else:
        require(type(actual) is type(expected) and actual == expected, key)


def provenance(manifest, names, history):
    """Validate the source inventory without executing historical code."""
    sources = manifest["sources"]
    revisions = manifest["measurement_revisions"]
    require(
        sources["primary_implementation"] == protocol()["implementation"],
        "different primary implementation",
    )
    require(set(revisions) == set(names), "incomplete measurement revisions")
    fits = manifest["fits"]
    require(set(fits) == set(FITS), "different fitted array inventory")
    objects = set(sources.values()) | set(revisions.values())
    for value in (*objects, *fits.values()):
        require(re.fullmatch("[0-9a-f]{64}", value), "invalid revision or digest")
    if history:
        root = PROTOCOL.resolve().parents[1]

        def git(*args):
            return subprocess.run(
                ["git", *args], cwd=root, capture_output=True, check=False
            )

        for value in sorted(objects):
            check = git("merge-base", "--is-ancestor", value, "HEAD")
            require(check.returncode == 0, f"missing revision {value} in local history")
        expected = PROTOCOL.read_bytes()
        for value in sorted({sources["primary_design"], *revisions.values()}):
            original = git("cat-file", "blob", value + ":bench/protocol.json")
            require(
                original.returncode == 0 and original.stdout == expected,
                f"different primary protocol at {value}",
            )
        print(f"Verified {len(objects)} source revisions and the original protocol.")


def verify(directory, data=None, *, history=False):
    manifest = json.loads((directory / "manifest.json").read_text())
    scope = manifest["scope"]
    names = suites(scope)
    require(
        {p.stem for p in directory.glob("*.csv")} == set(names),
        "evidence tables do not match the declared scope",
    )
    for name, value in records(directory, scope).items():
        require(manifest[name] == value, "different " + name)
    provenance(manifest, names, history)
    print(f"Verified {len(names)} tables and settings for {scope}.", flush=True)
    if data:
        for name in FITS:
            require(
                checksum(data / name) == manifest["fits"][name], "different " + name
            )
        print("Verified fitted arrays.", flush=True)
    saved = json.loads((directory / "summary.json").read_text())
    recomputed = analyze(directory, names)
    compare(json.loads(json.dumps(recomputed, allow_nan=False)), saved)
    print("Reproduced every reported statistic from the paired tables.")


def verify_complete(directory, data=None, *, history=False):
    """Verify the main study and follow-ups as one collection."""
    from . import (
        benefit_report,
        carry_report,
        interleave,
        loop_report,
        paired_depth,
        paired_precision,
        portability,
        projection_report,
        route_report,
    )

    studies = {
        "numerics": (carry_report, directory),
        "projection": (projection_report, directory),
        "portable": (portability, directory),
        "depth": (loop_report,),
        "routing": (route_report,),
        "paired": (paired_depth,),
        "precision": (paired_precision, directory / "paired"),
        "benefit": (benefit_report, directory),
        "interleaving": (interleave, directory),
    }
    main = json.loads((directory / "manifest.json").read_text())
    require(main["scope"] == "all", "expected the full comparison")
    files = {directory / k for k in (*main["evidence"], "manifest.json")}
    for name in studies:
        folder = directory / name
        doc = json.loads((folder / "manifest.json").read_text())
        files.update(folder / k for k in (*doc["evidence"], "manifest.json"))
        for k, v in doc["fits"].items():
            if k in main["fits"]:
                require(main["fits"][k] == v, f"different shared fit {name}/{k}")

    evidence = {p for p in directory.rglob("*") if p.suffix in (".csv", ".json")}
    require(evidence == files, "missing or unlisted evidence")
    verify(directory, data, history=history)
    for name, (module, *reference) in studies.items():
        module.verify(directory / name, *reference, data=data, history=history)
    count = sum(p.suffix == ".csv" for p in files)
    print(
        f"Verified {count} tables across the main study and {len(studies)} follow-ups."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--data", type=Path, help="check the fitted arrays as well")
    parser.add_argument(
        "--history", action="store_true", help="check revisions in a full Git clone"
    )
    parser.add_argument(
        "--complete", action="store_true", help="include all follow-up archives"
    )
    args = parser.parse_args()
    check = verify_complete if args.complete else verify
    check(args.directory, args.data, history=args.history)
