"""Verify C4 evidence, optionally from a full clone or with the original inputs."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from bench import population
from bench.archive import checksum, compare
from bench.assets import ASSETS, digest
from bench.retention_design import FITS, PLANS, QUALITY
from bench.retention_order import THREADS
from bench.retention_report import report
from bench.retention_rows import require

BASE = ("scores.csv", "replica.csv", "text_time.csv", "records_time.csv")
EXTRA = {
    "rwkv": ("cuts.csv",),
    "bolt": ("allocation.csv", "replica_allocation.csv", "forecasts.csv"),
}
PACKAGES = (
    "numpy",
    "pyarrow",
    "pybind11",
    "safetensors",
    "scipy",
    "tokenizers",
    "torch",
    "transformers",
)


def read_json(path):
    def unique(items):
        result = dict(items)
        require(len(items) == len(result), "duplicate JSON key")
        return result

    def reject(value):
        raise ValueError(f"invalid JSON constant {value}")

    return json.loads(
        path.read_text(encoding="ascii"),
        object_pairs_hook=unique,
        parse_constant=reject,
    )


def table_hashes(folder, model):
    names = (*BASE, *EXTRA[model], "summary.json")
    return {name: digest(folder / name) for name in names}


def sources():
    return {
        "checkpoints": {k: ASSETS[k][1] for k in PLANS},
        "training": ASSETS["wiki"][1],
        "c4": {
            "revision": population.REVISION,
            "shard": population.SHARD,
            "sha256": population.CHECKSUM,
            "tokens": population.TOKEN_DIGEST,
            "trials": population.TRIAL_DIGEST,
        },
    }


def inputs(data, model):
    """Verify tokenized windows, target construction, weights and full fit contents."""
    for key in ("wiki", *PLANS):
        _, _, directory, files = ASSETS[key]
        for filename, sha in files.items():
            if key == "wiki" and filename != "train.parquet":
                continue
            if key in PLANS and key != model and filename.endswith(".safetensors"):
                continue
            path = data / directory / filename
            require(digest(path) == sha, f"input mismatch for {filename}")
    require(
        digest(data / "c4" / population.SHARD) == population.CHECKSUM,
        "different C4 shard",
    )
    population.load(data, data / "population.npz")
    return {file: checksum(data / file) for file in FITS[model]}


def provenance(model, service):
    """Inspect only committed blobs in the local repository, without running them."""
    repo = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo)

    start = QUALITY[model]
    git("merge-base", "--is-ancestor", start, service)
    git("merge-base", "--is-ancestor", service, "HEAD")
    # Bind the analysis to the original population, scorer and test definitions.
    for name in ("population", "retention", "retention_stats", f"{model}_retention"):
        file = f"bench/{name}.py"
        orig = git("cat-file", "blob", start + ":" + file)
        require(orig == (repo / file).read_bytes(), f"changed {file}")
    for name in ("retention_order", "retention_service"):
        file = f"bench/{name}.py"
        src = git("cat-file", "blob", service + ":" + file)
        require(src == (repo / file).read_bytes(), f"changed {file}")


def verify(folder, model, data=None, *, history=False):
    """Require all evidence files, recompute every entry and return the decisions."""
    require(model in PLANS, "unknown study")
    inventory = {*BASE, *EXTRA[model], "summary.json", "manifest.json"}
    require(
        {p.name for p in folder.iterdir()} == inventory
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "unexpected file inventory",
    )
    spec = read_json(folder / "manifest.json")
    require(
        set(spec)
        == {
            "model",
            "schema",
            "quality_revision",
            "service_revision",
            "sources",
            "runtime",
            "fits",
            "evidence",
        }
        and spec["model"] == model
        and spec["schema"] == "wigra.c4.v1"
        and spec["quality_revision"] == QUALITY[model],
        "unexpected study design",
    )
    require(spec["sources"] == sources(), "source inventory")
    require(set(spec["fits"]) == set(FITS[model]), "calibration inventory")
    for value in [spec["service_revision"], *spec["fits"].values()]:
        require(
            isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value),
            "invalid digest or revision",
        )
    require(table_hashes(folder, model) == spec["evidence"], "changed evidence")
    runtime = spec["runtime"]
    require(
        set(runtime)
        == {
            "architecture",
            "cpu",
            "compiler",
            "python",
            "packages",
            "quality_threads",
            "service_threads",
        }
        and set(runtime["packages"]) == set(PACKAGES)
        and runtime["quality_threads"] == 1
        and runtime["service_threads"] == THREADS,
        "incorrect execution settings",
    )
    for label in ("architecture", "cpu", "compiler"):
        require(
            re.fullmatch(r"[a-zA-Z0-9_. ()+-]{1,80}", runtime[label]),
            "invalid platform",
        )
    for value in (runtime["python"], *runtime["packages"].values()):
        require(re.fullmatch(r"[0-9][a-zA-Z0-9_+.-]{0,30}", value), "invalid version")
    if history:
        provenance(model, spec["service_revision"])
    if data is not None:
        require(inputs(data, model) == spec["fits"], "calibration mismatch")
    result = report(folder, model)
    compare(result, read_json(folder / "summary.json"))
    return result["decision"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(PLANS))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    decision = verify(args.directory, args.model, args.data, history=args.history)
    print(json.dumps(decision, sort_keys=True, allow_nan=False))
