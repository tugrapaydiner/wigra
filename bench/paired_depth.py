"""Replicate the effect of paired layer visits on updated and unchanged records."""

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .archive import checksum, compare
from .assets import ASSETS, digest
from .benefit import BACKGROUND, HELD_OUT, OFFSET
from .evidence import require
from .inference import intervals
from .loop_cost import BRANCHES, BUDGET, QUERY, resources, state_bytes
from .loop_report import (
    SCORES,
    allocation,
    check_changes,
    check_responses,
    outcomes,
    table,
)
from .loop_tasks import LENGTH

FITS = ("transform.pt", "response.pt")
DESIGN = {
    "guarded": ("stock", "pair", "cycle"),
    "guardrate": ("stock", "pair"),
    "kivi32": ("stock", "pair"),
}
NAMES = [f"{c}_{p}" for c, paths in DESIGN.items() for p in paths]
TARGET = "guarded_pair"
SAMPLE_SEED = 639017
TRIAL_OFFSET = 2_000_000
INFERENCE = {"alpha": 0.01, "replicates": 300_000, "seed": 418201, "margin": 0.01}


def units():
    rng = np.random.default_rng(SAMPLE_SEED)
    return sorted(
        int(i) - OFFSET + TRIAL_OFFSET for i in rng.permutation(HELD_OUT)[:512]
    )


def examples(data, tokenizer, selected):
    from .benefit_eval import background, body
    from .loop_tasks import ledger

    texts = background(data)
    for u in selected:
        text = body(texts[u - TRIAL_OFFSET])
        ids = tokenizer.encode(text, add_special_tokens=False)
        require(len(text) == 8192 and len(ids) >= LENGTH, "different paper background")
        yield ledger(u, [tokenizer.bos_token_id, *ids], tokenizer)


def evaluate(model, transform, example):
    import torch

    from wigra.bolt import Cursor, prefill
    from wigra.loop import Readout, prime

    from .loop_eval import allocation as changes
    from .loop_eval import encode, letters, precision, resource_record, score

    full, probes = prefill(model, example.prompt)
    reference = None
    for codec, paths in DESIGN.items():
        prefix = encode(codec, full, probes, transform)
        if codec == "guarded":
            reference = precision(prefix)
        geometry = changes(prefix, codec, reference)
        ids = torch.tensor(example.suffix)
        require(ids.shape == (BRANCHES, QUERY), "different suffix lengths")
        cursor = Cursor(prefix, QUERY, BRANCHES)
        prime(model, cursor, ids[:, :-1])
        state = Readout(model, cursor, ids[:, -1:])
        for name in paths:
            z = letters(model, state.finish(name), example.choices)
            costs = resource_record("ledger", codec, name, prefix, cursor)
            require(cursor.seen == QUERY, "changed cursor position")
            for record in score(example, z):
                yield {
                    "unit": example.unit,
                    "codec": codec,
                    "path": name,
                    **record,
                    **geometry,
                    **costs,
                }


def run(data, output, selected):
    from types import SimpleNamespace

    import torch

    from wigra.bolt import load

    from .assets import BOLT
    from .bolt_eval import parameters
    from .loop_cost import check_tower

    torch.set_num_threads(2)
    model, tokenizer = load(data / BOLT)
    check_tower(model)
    params = SimpleNamespace(data=data, methods=list(DESIGN), length=LENGTH)
    transform, _ = parameters(params, BUDGET)
    with torch.inference_mode(), output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCORES, lineterminator="\n")
        writer.writeheader()
        for ex in examples(data, tokenizer, selected):
            writer.writerows(evaluate(model, transform, ex))
            f.flush()
            print(ex.unit, flush=True)


def read(path, papers):
    left = {(u, m, t) for u in papers for m in NAMES for t in ("file", "bin")}
    rows, states = {}, {}
    for row in table(path, SCORES):
        u, c, p = row["unit"], row["codec"], row["path"]
        key = u, f"{c}_{p}", row["task"]
        require(key in left, "duplicate or unexpected lookup")
        left.remove(key)
        check_responses(row, True)
        fixed = resources("ledger", p, c)
        require(
            row["state_bytes"] == state_bytes(row["global_bytes"], BRANCHES, QUERY)
            and all(row[k] == v for k, v in fixed.items()),
            "different compute or storage",
        )
        spec = allocation(row)
        require(states.setdefault((u, c), spec) == spec, "inconsistent prefix")
        rows[key] = row
    require(not left, "missing paired lookup")
    for u in papers:
        check_changes(states[u, "guardrate"], states[u, "guarded"])
    return rows


def analysis(rows, papers):
    def hits(m, label="file"):
        return np.array([list(map(int, rows[i, m, label]["answers"])) for i in papers])

    # Each observation is a paired difference for one complete paper.
    file = {m: hits(m) for m in NAMES}
    scores = {m: (file[TARGET] - file[m]).mean(1) for m in NAMES if m != TARGET}
    scores["direct"] = (hits(TARGET, "bin") - hits("guarded_stock", "bin")).mean(1)
    for codec in DESIGN:
        change = file[codec + "_pair"] - file[codec + "_stock"]
        updated, unchanged = change[:, :4].mean(1), change[:, 4:].mean(1)
        if codec == "guarded":
            scores.update(updated=updated, unchanged=unchanged)
        scores[codec + "_interaction"] = updated - unchanged
    require(len(scores) == 12, "different family")
    radius = np.array([2 if k.endswith("_interaction") else 1 for k in scores])
    x = np.column_stack(list(scores.values()))
    limits = intervals(
        x / radius,
        INFERENCE["alpha"] / (2 * len(scores)),
        INFERENCE["replicates"],
        INFERENCE["seed"],
        bounded=True,
    )
    effects = {
        key: {
            "mean": float(x[:, j].mean()),
            **{k: (v[:, j] * radius[j]).tolist() for k, v in limits.items()},
        }
        for j, key in enumerate(scores)
    }
    controls = [m for m in NAMES if m != TARGET]
    lower, upper = np.min([effects[m]["envelope"] for m in controls], axis=0)
    margin = INFERENCE["margin"]
    signs = [
        effects["updated"]["envelope"][0] > 0,
        effects["unchanged"]["envelope"][1] < 0,
        effects["guarded_interaction"]["envelope"][0] > 0,
    ]
    return {
        "outcomes": {
            t: {m: outcomes(rows, papers, m, t) for m in NAMES} for t in ("file", "bin")
        },
        "effects": effects,
        "best_control": min(controls, key=lambda m: effects[m]["mean"]),
        "minimum_interval": [float(lower), float(upper)],
        "quality": "passes"
        if lower > margin
        else "refuted"
        if upper < margin
        else "unresolved",
        "split_replicated": all(signs),
    }


def analyze(directory):
    papers = units()
    return analysis(read(directory / "pairs.csv", papers), papers)


def records(directory):
    return {
        "protocol": {
            "papers": units(),
            "sample_seed": SAMPLE_SEED,
            "offset": TRIAL_OFFSET,
            "background": BACKGROUND,
            "methods": NAMES,
            "target": TARGET,
            "prefix_budget": BUDGET,
            "inference": INFERENCE,
        },
        "inputs": {
            k: {"repository": ASSETS[k][0], "revision": ASSETS[k][1]}
            for k in ("bolt", "papers", "wiki")
        },
        "evidence": {
            file: digest(directory / file) for file in ("pairs.csv", "summary.json")
        },
    }


def verify(directory, data=None, *, history=False):
    manifest = json.loads((directory / "manifest.json").read_text())
    revision = manifest.pop("measurement_revision")
    fits = manifest.pop("fits")
    require(set(fits) == set(FITS), "unexpected calibration files")
    for h in (revision, *fits.values()):
        require(re.fullmatch("[0-9a-f]{64}", h), "invalid revision or digest")
    compare(manifest, records(directory), "manifest")
    if history:
        root = Path(__file__).resolve().parents[1]
        files = [
            "wigra",
            "cpp",
            *(
                f"bench/{k}.py"
                for k in (
                    "paired_depth",
                    "benefit",
                    "benefit_eval",
                    "loop_tasks",
                    "loop_cost",
                    "loop_eval",
                    "loop_report",
                    "bolt_eval",
                    "inference",
                )
            ),
        ]
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", revision, "HEAD"],
            cwd=root,
            check=True,
        )
        subprocess.run(
            ["git", "diff", "--quiet", revision, "HEAD", "--", *files],
            cwd=root,
            check=True,
        )
    if data:
        from .benefit_eval import audit

        audit(data)
        for k in FITS:
            require(checksum(data / k) == fits[k], "different " + k)
    compare(analyze(directory), json.loads((directory / "summary.json").read_text()))
    print("Verified paired reads on replacement records and all 12 contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--data", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", type=Path, help="measure a new CSV using --data")
    action.add_argument(
        "--output", type=Path, help="analyze pairs.csv into a new summary"
    )
    action.add_argument("--history", action="store_true")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    if not args.run and (args.first or args.count is not None):
        parser.error("paper selection requires --run")
    if args.run:
        selected = units()[args.first :][: args.count]
        if (
            not args.data
            or args.first < 0
            or not selected
            or args.count not in (None, len(selected))
        ):
            parser.error("expected --data and a valid paper range")
        run(args.data, args.directory / args.run, selected)
    elif args.output:
        if args.data:
            parser.error("--data is for measurements and verification")
        result = analyze(args.directory)
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    else:
        verify(args.directory, args.data, history=args.history)
