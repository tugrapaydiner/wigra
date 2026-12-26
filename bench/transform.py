"""Learn fixed analysis and synthesis matrices for the six Bolt cache sources."""

import argparse
from pathlib import Path

import torch

from wigra.bolt import SOURCES, load, prefill
from wigra.cache import Observation

from .assets import BOLT
from .tasks import wiki


def normalize(x):
    return x / x.diagonal().mean().clamp_min(1e-14)


def basis(covariance, metric, shrink=0.10):
    """Weighted PCA with a regularized read metric, fitted in double precision."""
    eye = torch.eye(len(metric), dtype=metric.dtype)
    root = torch.linalg.cholesky((1 - shrink) * normalize(metric) + shrink * eye)
    _, vectors = torch.linalg.eigh(root.T @ covariance @ root)
    analysis = root @ vectors.flip(1)
    synthesis = torch.linalg.solve(analysis, eye)
    if not torch.allclose(analysis @ synthesis, eye, atol=1e-8):
        raise ArithmeticError("ill-conditioned basis")
    return analysis.float(), synthesis.float()


def outputs(model):
    # Attended vectors from the same source can pass through several output
    # projections. Sum the block diagonal of their joint read metric.
    weights = {i: 0 for i in SOURCES}
    for layer in model.model.layers:
        attn = layer.self_attn
        if attn.is_sliding:
            continue
        source = min(attn.layer_idx, SOURCES[-1])
        blocks = attn.o_proj.weight.double().view(-1, attn.head_dim)
        weights[source] = weights[source] + blocks.T @ blocks
    return weights


class Moments:
    def __init__(self):
        self.queries = {i: 0 for i in SOURCES}
        self.features = {(i, j): 0 for i in SOURCES for j in (0, 1)}
        self.impact = {key: 0 for key in self.features}
        self.count = 0

    def add(self, pairs, probes):
        self.count += 1
        for source in SOURCES:
            pair = pairs[source]
            obs = Observation.from_prefix(pair, probes[source])
            q = obs.q.double()
            self.queries[source] += q.T @ q
            # Average sensitivity to independent white noise of unit variance
            # in each coordinate. The value metric has mean diagonal one.
            p2 = obs.p.square()
            key = (p2 * (1 - obs.p).square() * obs.leverage).sum(1)
            self.impact[source, 0] += key.double() @ q.square().mean(1)
            self.impact[source, 1] += p2.double().sum()
            for j, x in enumerate(pair.double()):
                # The first tokens will be stored exactly.
                x = x[4:] - x[4:].mean(0)
                self.features[source, j] += x.T @ x

    def svd(self):
        """Fixed singular directions for the KV-COBRA control."""
        result = {}
        for (i, side), scatter in self.features.items():
            energy, axes = torch.linalg.eigh(scatter)
            weight = energy.clamp_min(0)
            if side == 0:
                weight *= (axes.T @ self.queries[i] @ axes).diagonal().clamp_min(0)
            order = torch.argsort(weight, descending=True, stable=True)
            result[i, side] = {
                "frame": axes[:, order].float().contiguous(),
                "weight": weight[order],
            }
        return result

    def finish(self, projectors):
        if not self.count:
            raise ValueError("empty calibration set")
        result = {}
        for (source, j), cov in self.features.items():
            metric = self.queries[source] if j == 0 else projectors[source]
            analysis, synthesis = basis(cov, metric)
            energy = (analysis.double().T @ cov @ analysis.double()).diagonal()
            impact = self.impact[source, j] / self.count
            result[source, j] = {
                "analysis": analysis,
                "synthesis": synthesis,
                "energy": (energy / self.count).float(),
                "impact": float(impact),
            }
        return result


@torch.inference_mode()
def fit(args):
    torch.set_num_threads(args.threads)
    model, tok = load(args.data / BOLT)
    stats = Moments()
    for example in wiki(args.data, tok, "train", args.length, args.count, 64):
        prefix, q = prefill(model, example.prefix, 64)
        stats.add(prefix.global_kv.pairs, q)
        print("fit", example.unit, flush=True)
    with args.out.open("xb") as out:
        torch.save(stats.svd() if args.svd else stats.finish(outputs(model)), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--svd", action="store_true")
    fit(p.parse_args())
