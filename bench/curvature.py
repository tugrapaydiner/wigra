"""Estimate a directional KL metric from frozen Bolt training continuations."""

import argparse
from pathlib import Path

import torch

from bench.assets import BOLT
from bench.tasks import wiki
from bench.transform import normalize, outputs
from wigra.bolt import SOURCES, Cursor, DenseKV, Prefix, load, logits, prefill

COUNT = 12
REPEATS = 4
SINKS = 4


def tangent(probability, generator):
    """Random logit cotangent with covariance diag(p) - p p^T."""
    a = torch.randn(probability.shape, generator=generator) * probability.sqrt()
    return a - probability * a.sum(-1, keepdim=True)


@torch.enable_grad()
def probe(model, prompt, suffix, index):
    """Differentiate w.r.t. dense prefix tensors only, in the model dtype."""
    state = {i: prompt.global_kv.read(i).clone().requires_grad_() for i in SOURCES}
    local = {i: x.clone() for i, x in prompt.local.items()}
    copy = Prefix(prompt.length, local, DenseKV(state))
    opts = Cursor(copy, len(suffix)).inputs(model, suffix)
    for key in ("input_ids", "position_ids"):
        opts[key] = opts[key].clone()
    opts["attention_mask"] = {k: v.clone() for k, v in opts["attention_mask"].items()}
    h = model.model(**opts).last_hidden_state
    cap = model.config.final_logit_softcapping
    z = (torch.tanh(model.lm_head(h) / cap) * cap).float()
    if index == 0:
        dense = logits(model, Cursor(prompt, len(suffix)).hidden(model, suffix))
        if not torch.equal(dense, z):
            raise ArithmeticError("calibration forward differs from inference")
    p = z.detach().softmax(-1)
    rng = torch.Generator().manual_seed(5632 + index)
    for j in range(REPEATS):
        yield torch.autograd.grad(
            z,
            tuple(state.values()),
            grad_outputs=tangent(p, rng),
            retain_graph=j + 1 < REPEATS,
        )


def blocks(gradients):
    """Retain feature blocks, summing over token positions and averaging draws."""
    sample = {}
    count = 0
    for draw in gradients:
        count += 1
        for i, grad in zip(SOURCES, draw, strict=True):
            if grad.shape != (2, 1024, 512) or not grad.isfinite().all():
                raise ArithmeticError("invalid prefix gradient")
            for j in (0, 1):
                x = grad[j, SINKS:].double()
                sample[i, j] = sample.get((i, j), 0.0) + (x.T @ x) / REPEATS
    if count != REPEATS:
        raise ValueError("missing calibration draws")
    return sample


class Moments:
    def __init__(self):
        self.count = 0
        self.fisher = {}
        self.cov = {}
        self.query = {}

    def add(self, pairs, queries, gradients):
        sample = blocks(gradients)
        for key, g in sample.items():
            i, j = key
            x = pairs[i][j, SINKS:].double()
            x = x - x.mean(0)
            self.cov[key] = self.cov.get(key, 0.0) + x.T @ x
            self.fisher[key] = self.fisher.get(key, 0.0) + g
        for i in SOURCES:
            q = queries[i].flatten(0, 1).double()
            self.query[i] = self.query.get(i, 0.0) + q.T @ q
        self.count += 1

    def finish(self, projections, transform, slopes):
        if self.count != COUNT:
            raise ValueError("incomplete calibration population")
        result = {}
        for key, cov in self.cov.items():
            i, j = key
            metric = self.query[i] if j == 0 else projections[i]
            prior = normalize(metric)
            f = self.fisher[key]
            fit = transform[key]
            a, s = fit["analysis"], fit["synthesis"]
            energy = ((a.double().T @ cov) @ a.double()).diagonal()
            impact = fit["impact"]
            response = slopes[key] ** 0.5 * float(f.diagonal().mean()) ** 0.5

            def diagonal(m, frame=s):
                r = frame.double()
                return (r @ m @ r.T).diagonal().clamp_min(1e-9).float()

            base = diagonal(0.9 * prior + 0.1 * torch.eye(512, dtype=torch.float64))
            weight = response * (0.35 * diagonal(normalize(f)) + 0.65 * base)
            reference = impact * diagonal(prior).clamp_min(0.01) if j == 0 else impact
            if (
                not torch.all(torch.isfinite(weight) & (weight > 0))
                or not energy.isfinite().all()
            ):
                raise ArithmeticError("invalid directional costs")
            result[key] = {
                "analysis": a,
                "synthesis": s,
                "energy": energy.float().clamp_min(0) / self.count,
                "weight": weight,
                "impact": impact,
                "reference": reference,
            }
        return result


def fit(data, destination):
    model, tok = load(data / BOLT)
    model.requires_grad_(False)
    transform = torch.load(data / "transform.pt", map_location="cpu", weights_only=True)
    slopes = torch.load(data / "response.pt", map_location="cpu", weights_only=True)
    stats = Moments()
    for index, ex in enumerate(wiki(data, tok, "train", 1024, COUNT, 64)):
        prefix, q = prefill(model, ex.prefix, 64)
        stats.add(
            prefix.global_kv.pairs, q, probe(model, prefix, ex.suffixes[0], index)
        )
        print("estimated", ex.unit, flush=True)
    result = stats.finish(outputs(model), transform, slopes)
    with destination.open("xb") as out:
        torch.save(result, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit(args.data, args.out)
