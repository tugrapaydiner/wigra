"""Evaluate decoder depth on a fixed Bolt prefix and exact suffix states."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import torch

from wigra.bolt import Cursor, load, logits, prefill
from wigra.loop import Readout, folded_probes, prime

from .anchor import read
from .assets import BOLT
from .bolt_eval import compress_method, parameters
from .loop_cost import (
    BRANCHES,
    BUDGET,
    CODECS,
    DIRECTIONS,
    QUERY,
    check_tower,
    paths,
    resources,
    state_bytes,
    units,
)
from .loop_tasks import LENGTH, TAIL, samples


def setup(data, threads):
    torch.set_num_threads(threads)
    model, tokenizer = load(data / BOLT)
    check_tower(model)
    args = SimpleNamespace(methods=CODECS["ledger"], data=data, length=LENGTH)
    transform, _ = parameters(args, BUDGET)
    return model, tokenizer, transform, read(data)


def letters(model, hidden, choices):
    # Softcap the 26 tied output rows in FP32. Every target is scored
    # against exactly the same alphabet, in alphabetical order.
    weights = model.lm_head.weight[choices].float()
    z = hidden[:, 0].float() @ weights.T
    cap = model.config.final_logit_softcapping
    return torch.tanh(z / cap) * cap


def bits(mask):
    return "".join(str(int(v)) for v in mask)


def score(example, logit):
    if not logit.isfinite().all():
        raise ValueError("nonfinite logits")
    target = torch.tensor(example.targets)
    prob = logit.log_softmax(-1)
    loss = -prob.gather(1, target[:, None]).flatten().double()
    predicted = prob.argmax(dim=1)
    correct = predicted == target
    if example.choices:
        stale = torch.tensor(example.obsolete * 2) == predicted
        for i, label in enumerate(("bin", "file")):
            sl = slice(8 * i, 8 * (i + 1))
            yield {
                "task": label,
                "tokens": 8,
                "matched": int(correct[sl].sum()),
                "answers": bits(correct[sl]),
                "obsolete": bits(stale[sl]),
                "nll_sum": loss[sl].sum().item(),
            }
    else:
        yield {
            "task": "text",
            "tokens": len(target),
            "matched": int(correct.sum()),
            "answers": "",
            "obsolete": "",
            "nll_sum": loss.sum().item(),
        }


def resource_record(task, codec, name, prefix, cursor):
    size = prefix.global_kv.nbytes
    if codec != "dense" and size > BUDGET:
        raise ValueError("global KV budget exceeded")
    if state_bytes(size, cursor.batch, cursor.limit) != cursor.nbytes:
        raise ValueError("prefix and continuation storage disagree")
    return dict(
        global_bytes=size,
        state_bytes=cursor.nbytes,
        **resources(task, name, codec),
    )


def encode(codec, full, probes, transform):
    if codec == "visits":
        return compress_method(
            "guarded", full, folded_probes(probes), BUDGET, transform
        )
    return compress_method(codec, full, probes, BUDGET, transform)


def precision(prefix):
    return torch.stack(
        [
            prefix.global_kv.rows[layer, index].precision
            for layer in (4, 9, 14)
            for index in (0, 1)
        ]
    ).short()


def allocation(prefix, codec, reference):
    # Diagnostic comparisons only. The encoder never sees the reference.
    if codec not in DIRECTIONS:
        return {"ranks": "", "bitplanes": "", "moved": 0, "flips": 0}
    live = precision(prefix)
    moved = (live - reference).abs().sum().item() // 2
    flips = ((live > 0) != (reference > 0)).sum().item()

    def vector(x):
        return " ".join(map(str, x.tolist()))

    return {
        "ranks": vector(live.count_nonzero(1)),
        "bitplanes": vector(live.sum(1)),
        "moved": moved,
        "flips": flips,
    }


class _SharedReadout(Readout):
    """Reuse common computations only when evaluating several paths.

    The prefix, features, masks and positions are fixed for this readout.
    Tensor keys keep inputs alive and match by identity. The latency runner
    executes each schedule on its own without this evaluation workspace.
    """

    def __init__(self, model, cursor, ids):
        super().__init__(model, cursor, ids)
        self.saved = {}

    def _layer(self, index, x, cursor=None):
        if cursor is not None or index >= 30:
            return super()._layer(index, x, cursor)
        key = index, x
        if key not in self.saved:
            self.saved[key] = super()._layer(index, x)
        return self.saved[key]


@torch.inference_mode()
def evaluate(model, transform, gates, example, task):
    # Neither the question nor the target is an argument to compression.
    full, probes = prefill(model, example.prompt)
    reference = None
    for codec in CODECS[task]:
        prefix = encode(codec, full, probes, transform)
        if codec == "guarded":
            reference = precision(prefix)
        diagnostic = allocation(prefix, codec, reference)
        ids = torch.as_tensor(example.suffix)
        size = (BRANCHES, QUERY) if task == "ledger" else (1, TAIL)
        if ids.shape != size:
            raise ValueError("unexpected suffix shape")
        cursor = Cursor(prefix, size[1], size[0])
        if task == "ledger":
            prime(model, cursor, ids[:, :-1])
            ids = ids[:, -1:]
        state = _SharedReadout(model, cursor, ids)
        for name in paths(codec):
            y = state.finish(name, gates)
            if cursor.seen != size[1]:
                raise ValueError("depth changed continuation length")
            result = (
                letters(model, y, example.choices)
                if example.choices
                else logits(model, y)[0]
            )
            costs = resource_record(task, codec, name, prefix, cursor)
            for record in score(example, result):
                yield {
                    "unit": example.unit,
                    "codec": codec,
                    "path": name,
                    **record,
                    **diagnostic,
                    **costs,
                }


def run(data, output, task, selected, threads):
    model, tokenizer, transform, gates = setup(data, threads)
    writer = None
    with output.open("x", newline="") as f:
        for sample in samples(data, tokenizer, selected, task):
            for row in evaluate(model, transform, gates, sample, task):
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(task, sample.unit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("task", choices=["text", "ledger"])
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    chosen = units()
    if (
        not 0 <= args.first < len(chosen)
        or args.count is not None
        and not (1 <= args.count <= len(chosen) - args.first)
    ):
        parser.error("invalid paper subset")
    chosen = chosen[args.first :][: args.count]
    run(args.data, args.output, args.task, chosen, args.threads)
