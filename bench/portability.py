"""Sensitivity of the 100-book paired comparison to native CPU code generation."""

import argparse
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

from .archive import checksum, compare
from .assets import digest
from .evidence import read, require
from .inference import intervals

PLAN = {
    "table": "pivot_pg",
    "alpha": 0.01,
    "replicates": 250_000,
    "seed": 259916,
    "perplexity_factor": 1.005,
    "target": "causal16x8",
    "controls": ["adaptive16x8", "branch16x8"],
}
FITS = ("calibration.npz", "forecast.npz", "quotas-16-compactx8.npz")


def analyze(portable, baseline):
    """One simultaneous family on NLL scales. Each row is one book."""
    a, b = (read(folder, PLAN["table"]) for folder in (baseline, portable))
    for index in a:
        for k, v in a[index].items():
            if k not in ("nll_sum", "second_half_sum", "correct"):
                require(v == b[index][k], "different inputs or resource accounting")

    def values(table, m):
        return np.array(
            [table[u, "", m]["nll_sum"] / table[u, "", m]["tokens"] for u in range(100)]
        )

    target = PLAN["target"]
    names = [target, *PLAN["controls"]]
    n = {m: values(a, m) for m in names}
    g = {m: values(b, m) for m in names}
    methods = {}
    columns = {}
    for m in names:
        gain = n[m] - g[m]
        columns["build_" + m] = gain
        methods[m] = {
            "native_ppl": float(np.exp(n[m].mean())),
            "portable_ppl": float(np.exp(g[m].mean())),
            "mean_absolute_nll_change": float(np.abs(gain).mean()),
            "largest_absolute_nll_change": float(np.abs(gain).max()),
            "distinct_losses": int(np.count_nonzero(gain)),
        }
    reversals = {}
    for m in PLAN["controls"]:
        first = n[m] - n[target]
        second = g[m] - g[target]
        columns["native_" + m] = first
        columns["portable_" + m] = second
        columns["interaction_" + m] = second - first
        reversals[m] = {
            "opposite_signs": int(np.sum(first * second < 0)),
            "ties_in_either": int(np.sum((first == 0) | (second == 0))),
        }

    x = np.column_stack(list(columns.values()))
    require(x.shape == (100, 9), "incomplete comparisons")
    tail = PLAN["alpha"] / (2 * x.shape[1])
    bands = intervals(x, tail, PLAN["replicates"], PLAN["seed"], bounded=False)
    threshold = math.log(PLAN["perplexity_factor"])
    effects = {}
    for j, k in enumerate(columns):
        lo, hi = bands["envelope"][:, j].tolist()
        effects[k] = {
            "mean": float(x[:, j].mean()),
            "interval": [lo, hi],
            "within_factor": bool(-threshold < lo and hi < threshold),
        }
    return {"methods": methods, "book_comparisons": reversals, "effects": effects}


def records(directory, baseline):
    primary = json.loads((baseline / "manifest.json").read_text())
    return {
        "protocol": PLAN,
        "measurement_revision": primary["measurement_revisions"][PLAN["table"]],
        "fits": {name: primary["fits"][name] for name in FITS},
        "reference": digest(baseline / "pivot_pg.csv"),
        "evidence": {
            name: digest(directory / name) for name in ("pivot_pg.csv", "summary.json")
        },
    }


def verify(directory, baseline, data=None, *, history=False):
    manifest = json.loads((directory / "manifest.json").read_text())
    analysis = manifest.pop("analysis_revision")
    revision = manifest["measurement_revision"]
    for item in (analysis, revision, *manifest["fits"].values()):
        require(re.fullmatch("[0-9a-f]{64}", item), "invalid revision or digest")
    compare(manifest, records(directory, baseline), "manifest")
    if history:
        root = Path(__file__).resolve().parents[1]
        for begin, end in ((revision, analysis), (analysis, "HEAD")):
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", begin, end], cwd=root, check=True
            )
        subprocess.run(
            [
                "git",
                "diff",
                "--exit-code",
                "--quiet",
                analysis,
                "HEAD",
                "--",
                "bench/portability.py",
                "bench/inference.py",
            ],
            cwd=root,
            check=True,
        )
    if data:
        for name in FITS:
            require(
                checksum(data / name) == manifest["fits"][name], "different " + name
            )
    compare(
        analyze(directory, baseline),
        json.loads((directory / "summary.json").read_text()),
    )
    print("Recomputed all nine paired comparisons for the two CPU builds.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--baseline", type=Path, help="directory with the original native table"
    )
    p.add_argument(
        "--output", type=Path, help="analyze a new run instead of checking a release"
    )
    p.add_argument("--history", action="store_true")
    p.add_argument("--data", type=Path)
    args = p.parse_args()
    baseline = args.baseline or args.directory.parent
    if args.output:
        if args.history or args.data:
            p.error("use --history and --data only for existing releases")
        result = analyze(args.directory, baseline)
        with args.output.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2, sort_keys=True)
            f.write("\n")
    else:
        verify(args.directory, baseline, args.data, history=args.history)
