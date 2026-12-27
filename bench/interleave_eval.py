"""Run each distinct interleaving of two ordered, half-step Bolt passes."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import torch

from wigra.bolt import Cursor, load, logits, prefill
from wigra.loop import Readout

from .assets import BOLT
from .bolt_eval import parameters
from .interleave import CORE, FIELDS, orders
from .loop_cost import BUDGET, check_tower, units
from .loop_eval import bits, encode
from .loop_tasks import LENGTH, TAIL, samples


def traverse(state):
    """Visit common prefixes once. Keep only the current branch alive."""
    branch = [state.prelude]
    previous = ""
    for word in orders():
        while not word.startswith(previous):
            branch.pop()
            previous = previous[:-1]
        for token in word[len(previous) :]:
            x = branch[-1]
            y = state._layer(20 + CORE.index(token), x)
            branch.append(torch.lerp(x.float(), y.float(), 0.5).to(y.dtype))
        previous = word
        z = branch[-1]
        for index in range(25, 35):
            z = state._layer(index, z)
        yield word, state.tower.norm(z)


@torch.inference_mode()
def evaluate(model, transform, example):
    full, probes = prefill(model, example.prompt)
    prefix = encode("guarded", full, probes, transform)
    cursor = Cursor(prefix, TAIL, 1)
    state = Readout(model, cursor, torch.tensor(example.suffix))
    tail = {i: t.clone() for i, t in cursor.tail.items()}

    def record(word, hidden):
        prob = logits(model, hidden)[0].log_softmax(-1)
        labels = torch.tensor(example.targets)
        losses = -prob.gather(1, labels[:, None]).flatten()
        if not losses.isfinite().all():
            raise ValueError("nonfinite target loss")
        return {
            "unit": example.unit,
            "path": word,
            "global_bytes": prefix.global_kv.nbytes,
            "hits": bits(prob.argmax(1) == labels),
            "nll_sum": losses.double().sum().item(),
            "losses": " ".join(map(str, losses.tolist())),
        }

    yield record("stock", state.finish("stock"))
    for word, hidden in traverse(state):
        yield record(word, hidden)
    if cursor.seen != TAIL or any(
        not torch.equal(cursor.tail[i], t) for i, t in tail.items()
    ):
        raise ArithmeticError("interleaving changed the committed suffix")


def run(data, output, selected):
    torch.set_num_threads(2)
    model, tokenizer = load(data / BOLT)
    check_tower(model)
    args = SimpleNamespace(data=data, methods=["guarded"], length=LENGTH)
    transform, _ = parameters(args, BUDGET)
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for example in samples(data, tokenizer, selected, "text"):
            writer.writerows(evaluate(model, transform, example))
            f.flush()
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
