"""Estimate downstream source sensitivities on training prompts only."""

import argparse
from pathlib import Path

import torch

from wigra.bolt import Cursor, DenseKV, Prefix, load, logits, prefill
from wigra.directions import project

from .assets import BOLT
from .tasks import wiki


def distribution(model, prompt, example):
    ids = example.suffixes[0]
    y = Cursor(prompt, len(ids)).hidden(model, ids)
    return logits(model, y).log_softmax(-1)


@torch.inference_mode()
def fit(args):
    torch.set_num_threads(args.threads)
    model, tok = load(args.data / BOLT)
    basis = torch.load(args.data / "transform.pt", weights_only=True)
    errors = {k: 0.0 for k in basis}
    energies = {k: 0.0 for k in basis}
    for ex in wiki(args.data, tok, "train", 1024, args.count, 64):
        prefix, q = prefill(model, ex.prefix)
        dense = prefix.global_kv.pairs
        uniform = project(dense, q, basis, budget=1228800, policy="uniform")
        ref = distribution(model, prefix, ex)
        prob = ref.exp()
        for source, x in dense.items():
            rounded = uniform.read(source)
            for j in (0, 1):
                replacement = x.clone()
                replacement[j] = rounded[j]
                prompt = Prefix(
                    prefix.length, prefix.local, DenseKV({**dense, source: replacement})
                )
                approx = distribution(model, prompt, ex)
                key = source, j
                errors[key] += (prob * (ref - approx)).double().sum().item()
                coords = (x[j, 4:].float() - x[j, 4:].float().mean(0)) @ basis[key][
                    "analysis"
                ]
                energies[key] += coords.double().square().sum().item()
        print("estimated", ex.unit, flush=True)
    slopes = {}
    for key, error in errors.items():
        if not error > 0 or not energies[key] > 0:
            raise ArithmeticError("degenerate calibration response")
        slopes[key] = error / energies[key]
    with args.out.open("xb") as f:
        torch.save(slopes, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--threads", type=int, default=4)
    fit(p.parse_args())
