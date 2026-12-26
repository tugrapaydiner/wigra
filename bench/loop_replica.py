"""Cross-check depth schedules with FP64 NumPy packing and stock Bolt hooks."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wigra.bolt import Cursor, Prefix, load, prefill

from .anchor import read
from .assets import BOLT
from .bolt_replica import Memory
from .loop_cost import BUDGET, paths, protocol
from .loop_tasks import samples


def pack(codec, full, probes, calibration):
    query = dict(probes)
    if codec == "visits":
        parts = query[14].chunk(5, dim=1)
        query[14] = torch.cat([parts[i] for i in (0, 1, 2, 2, 4)], dim=1)
    memory = Memory(full.global_kv.pairs, query, calibration, BUDGET, guarded=True)
    return Prefix(full.length, full.local, memory)


def dispatch(model, prefix, suffix):
    """Run the unmodified decoder order and retain the last 15 call inputs."""
    ids = torch.tensor(suffix)
    cursor = Cursor(prefix, ids.size(1), ids.size(0))
    if len(ids) > 1:
        # Execute even the unused consumers of the first 22 tokens.
        cursor.hidden(model, ids[:, :-1])
        ids = ids[:, -1:]
    calls = {}

    def capture(i):
        def remember(module, args, kwargs):
            calls[i] = module, args, kwargs

        return remember

    handles = [
        model.model.layers[i].register_forward_pre_hook(capture(i), with_kwargs=True)
        for i in range(20, 35)
    ]
    try:
        stock = cursor.hidden(model, ids)
    finally:
        for handle in handles:
            handle.remove()
    source = calls[20][1][0]
    saved = {i: t.clone() for i, t in cursor.tail.items()}

    def replay(name, gates):
        if name == "stock":
            return stock
        indices = list(range(20, 25)) * 2
        if name == "pair" or name.endswith("_pair"):
            indices.sort()
        folded = name.startswith(("fold", "anchor"))
        indices.extend(range(30 if folded else 25, 35))
        x = source
        for step, i in enumerate(indices):
            if step in (0, 5):
                base = x
            last = x
            module, args, kwargs = calls[i]
            x = module(x, *args[1:], **kwargs)
            if name == "block" and step in (4, 9):
                x = ((x.float() + base.float()) / 2).to(x.dtype)
            if name in ("cycle", "pair") and step < 10:
                x = ((x.float() + last.float()) / 2).to(x.dtype)
            if name.startswith("anchor") and step == 9:
                x = torch.lerp(source.float(), x.float(), gates[name]).to(x.dtype)
        if cursor.seen != cursor.limit or any(
            not torch.equal(t, cursor.tail[i]) for i, t in saved.items()
        ):
            raise ArithmeticError("replay changed a committed token")
        return model.model.norm(x)

    return replay


def evaluate(model, x, example):
    if example.choices:
        z = F.linear(x[:, 0].float(), model.lm_head.weight[example.choices].float())
        tasks = ("bin", "file")
    else:
        z = model.lm_head(x[0])
        tasks = ("text",)
    cap = model.config.final_logit_softcapping
    logits = ((z / cap).tanh() * cap).float()
    labels = torch.tensor(example.targets)
    losses = F.cross_entropy(logits, labels, reduction="none")
    predicted = logits.argmax(-1)
    for task, loss, answer, target in zip(
        tasks,
        losses.chunk(len(tasks)),
        predicted.chunk(len(tasks)),
        labels.chunk(len(tasks)),
        strict=True,
    ):
        hits = answer == target
        correct = old = ""
        if example.choices:
            correct = "".join(map(str, hits.int().tolist()))
            old = "".join(
                str(int(i == j))
                for i, j in zip(answer.tolist(), example.obsolete, strict=True)
            )
        yield {
            "task": task,
            "tokens": len(loss),
            "matched": int(hits.sum()),
            "answers": correct,
            "obsolete": old,
            "nll_sum": float(loss.double().sum()),
        }


@torch.inference_mode()
def rows(model, example, calibration, gates):
    full, probes = prefill(model, example.prompt)
    for codec in ("guarded", "visits"):
        prefix = pack(codec, full, probes, calibration)
        memory = prefix.global_kv
        planes = [int(np.sum(packet.precision)) for packet in memory.rows.values()]
        replay = dispatch(model, prefix, example.suffix)
        for name in paths(codec):
            x = replay(name, gates)
            for result in evaluate(model, x, example):
                yield {
                    "unit": example.unit,
                    "codec": codec,
                    "path": name,
                    **result,
                    "ranks": " ".join(map(str, memory.ranks())),
                    "bitplanes": " ".join(map(str, planes)),
                    "global_bytes": memory.nbytes,
                }


def run(data, output, papers):
    torch.set_num_threads(2)
    model, tok = load(data / BOLT)
    gates = read(data)
    calibration = torch.load(data / "transform.pt", weights_only=True)
    for key, value in torch.load(data / "response.pt", weights_only=True).items():
        calibration[key]["response"] = value
    writer = None
    with output.open("x", newline="") as f:
        for task in ("ledger", "text"):
            for ex in samples(data, tok, papers, task):
                for row in rows(model, ex, calibration, gates):
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
                print(task, ex.unit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output, protocol()["replica_papers"])
