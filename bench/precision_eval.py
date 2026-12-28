"""Cross two prefix encoders with two ways of executing the Bolt readout."""

import argparse
import csv
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from wigra.bolt import Cursor, Prefix, load, prefill
from wigra.loop import Readout, prime
from wigra.quant import Codes, unpack

from .assets import BOLT
from .bolt_eval import parameters
from .bolt_replica import Memory
from .evidence import require
from .loop_cost import BRANCHES, BUDGET, QUERY, check_tower
from .loop_eval import encode, letters, precision, score
from .loop_replica import dispatch
from .loop_tasks import LENGTH
from .paired_depth import DESIGN, examples, units
from .paired_precision import CELLS, PREFIXES, SCORES


class Kivi32:
    """Independent two-bit packing for the 1,024-token KIVI-32 condition.

    For this geometry the largest affordable exact tail is shorter than
    one group. All groups therefore use two bits plus two FP16 scalars.
    """

    def __init__(self, pairs):
        require(len(pairs) == 3, "different source count")
        self.groups = {}
        self.nbytes = 0
        for layer, pair in pairs.items():
            require(pair.shape == (2, LENGTH, 512), "different prefix geometry")
            k, v = pair.float().numpy()
            for j, a in enumerate((k.T, v)):
                blocks = a.reshape(-1, 32)
                lo = blocks.min(axis=1, keepdims=True)
                scale = ((blocks.max(axis=1, keepdims=True) - lo) / 3).astype("f2")
                code = np.rint((blocks - lo) / np.maximum(scale.astype("f4"), 1e-12))
                digits = code.clip(0, 3).astype("u1").reshape(-1, 8, 4)
                shifts = np.array([0, 2, 4, 6], dtype="u1")
                packed = np.bitwise_or.reduce(digits << shifts, axis=2)
                group = (lo.astype("f2"), scale, packed)
                self.groups[layer, j] = group
                self.nbytes += sum(x.nbytes for x in group)
        extra = 6 * 32 * 512 * (16 - 3) // 8
        require(self.nbytes <= BUDGET < self.nbytes + extra, "different tail")

    def length(self, layer):
        return LENGTH

    def read(self, layer):
        parts = []
        for j in range(2):
            lo, step, packed = self.groups[layer, j]
            digit = np.stack([(packed >> b) & 3 for b in (0, 2, 4, 6)], axis=2)
            x = digit.reshape(-1, 32) * step.astype("f4") + lo.astype("f4")
            parts.append(x.reshape(LENGTH, 512) if j else x.reshape(512, LENGTH).T)
        return torch.from_numpy(np.stack(parts)).bfloat16()


def alternate(codec, full, probes, transform):
    kv = full.global_kv.pairs
    if codec == "kivi32":
        packet = Kivi32(kv)
    else:
        packet = Memory(
            kv, probes, transform, BUDGET, guarded=True, prior_only=codec == "guardrate"
        )
    return Prefix(full.length, full.local, packet)


def replace_indices(original, reference, codec):
    """Change only code indices on directions with the same positive width.

    The two bitstreams have the same little-endian order within a row.
    Match by direction before copying because offsets can differ.
    """
    compared = [0, 0]
    changed = [0, 0]
    if codec == "kivi32":
        # This control has no directional packets. Repeat the original decoder.
        return original, compared, changed
    packet = copy(original.global_kv)
    packet.rows = {}
    for key, source in original.global_kv.rows.items():
        side = key[1]
        target = reference.global_kv.rows[key]
        row = copy(source)
        row.groups = dict(source.groups)
        for bits, group in source.groups.items():
            left = np.flatnonzero(source.precision.numpy() == bits)
            right = np.flatnonzero(target.precision == bits)
            common, a, b = np.intersect1d(
                left, right, assume_unique=True, return_indices=True
            )
            if not len(common):
                continue
            compared[side] += LENGTH * len(common)
            stream = target.groups[bits][1].reshape(len(right), -1)
            new = torch.from_numpy(stream[b])
            old = group.data[a]
            if not torch.equal(old, new):
                changed[side] += int((unpack(old, bits) != unpack(new, bits)).sum())
                raw = group.data.clone()
                raw[a] = new
                row.groups[bits] = Codes(bits, raw, group.norms)
        packet.rows[key] = row
    return Prefix(original.length, original.local, packet), compared, changed


def geometry(unit, codec, original, reference):
    hybrid, compared, indices = replace_indices(original, reference, codec)
    a, b = original.global_kv, reference.global_kv
    changed = torch.zeros((3, 2), dtype=torch.int64)
    layers = (4, 9, 14)
    for i in layers:
        x, y, z = a.read(i), b.read(i), hybrid.global_kv.read(i)
        require(
            x.shape == y.shape == z.shape == (2, LENGTH, 512), "different cache shape"
        )
        for t in (x, y, z):
            require(t.isfinite().all(), "nonfinite cache")
            if codec != "kivi32":
                require(torch.equal(x[:, :4], t[:, :4]), "different protected rows")
        for j, (first, last) in enumerate(((x, y), (x, z), (z, y))):
            changed[j] += (first != last).sum((1, 2))
    ranks = planes = ""
    moved = flips = 0
    if codec != "kivi32":
        p = precision(original).numpy()
        q = np.stack([b.rows[i, j].precision for i in layers for j in (0, 1)])
        ranks = " ".join(map(str, np.count_nonzero(q, axis=1)))
        planes = " ".join(map(str, q.sum(axis=1)))
        require(p.sum() == q.sum(), "different plane budget")
        moved = int(np.abs(p - q.astype("i2")).sum() // 2)
        flips = int(np.count_nonzero((p > 0) != (q > 0)))
    record = {
        "unit": unit,
        "codec": codec,
        "ranks": ranks,
        "bitplanes": planes,
        "global_bytes": b.nbytes,
        "transfers": moved,
        "support_changes": flips,
    }
    for side, name in enumerate(("key", "value")):
        record[f"{name}_codes"] = compared[side]
        record[f"{name}_substitutions"] = indices[side]
        record[f"{name}_changes"] = int(changed[0, side])
        record[f"{name}_index_effect"] = int(changed[1, side])
        record[f"{name}_remaining"] = int(changed[2, side])
    return hybrid, record


def decode(model, prefix, suffix, hooks):
    if hooks:
        replay = dispatch(model, prefix, suffix)
        return lambda path: replay(path, {})
    cursor = Cursor(prefix, QUERY, BRANCHES)
    ids = torch.tensor(suffix)
    prime(model, cursor, ids[:, :-1])
    return Readout(model, cursor, ids[:, -1:]).finish


def evaluate(model, transform, example):
    full, probes = prefill(model, example.prompt)
    prefixes, measurements = [], []
    for codec, paths in DESIGN.items():
        original = encode(codec, full, probes, transform)
        reference = alternate(codec, full, probes, transform)
        hybrid, record = geometry(example.unit, codec, original, reference)
        prefixes.append(record)
        caches = {"original": original, "numpy": reference, "indices": hybrid}
        for stage, (source, hooks) in CELLS.items():
            prefix = caches[source]
            read = decode(model, prefix, example.suffix, hooks)
            for path in paths:
                z = letters(model, read(path), example.choices)
                for record in score(example, z):
                    measurements.append(
                        {
                            "unit": example.unit,
                            "stage": stage,
                            "codec": codec,
                            "path": path,
                            **record,
                        }
                    )
            del read
    return prefixes, measurements


@torch.inference_mode()
def run(data, output, selected):
    torch.set_num_threads(2)
    model, tok = load(data / BOLT)
    check_tower(model)
    params = SimpleNamespace(data=data, methods=list(DESIGN), length=LENGTH)
    transform, _ = parameters(params, BUDGET)
    output.mkdir(parents=True, exist_ok=True)
    with (
        (output / "prefixes.csv").open("x", newline="") as fp,
        (output / "scores.csv").open("x", newline="") as fs,
    ):
        p = csv.DictWriter(fp, fieldnames=PREFIXES, lineterminator="\n")
        s = csv.DictWriter(fs, fieldnames=SCORES, lineterminator="\n")
        p.writeheader()
        s.writeheader()
        for example in examples(data, tok, selected):
            prefixes, scores = evaluate(model, transform, example)
            p.writerows(prefixes)
            s.writerows(scores)
            fp.flush()
            fs.flush()
            print(example.unit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    selected = units()[args.first :][: args.count]
    if args.first < 0 or not selected or args.count not in (None, len(selected)):
        parser.error("invalid paper range")
    run(args.data, args.output, selected)
