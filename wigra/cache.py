"""Causal allocation for residual matrix memory behind a KV cache."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .quant import Asymmetric, PageSVD, Rotated


@dataclass
class Observation:
    q: torch.Tensor
    p: torch.Tensor
    leverage: torch.Tensor
    log_odds: torch.Tensor

    @classmethod
    def from_prefix(cls, kv, probe):
        k, v = kv.float()
        w, heads, width = probe.shape
        n = len(k)
        q = probe.reshape(-1, width)
        mask = torch.arange(n)[None, :] > n - w + torch.arange(w)[:, None]
        scores = (q @ k.T).view(w, heads, n)
        scores.masked_fill_(mask[:, None, :], -torch.inf)
        # Bolt uses unit logit scaling. The observation suffix is causal,
        # even at a compression boundary where the entire prefix is known.
        scores = scores.flatten(0, 1)
        p = scores.softmax(-1)
        y = p @ v
        dist = v.square().sum(-1)[None] + y.square().sum(-1, keepdim=True) - 2 * y @ v.T
        # Compare v_i with the conditional output excluding i. Only
        # the maximum-probability position can make 1-p ill-conditioned.
        conditional = dist.clamp_min_(0) / (1 - p).clamp_min(0.5).square()
        log_odds = (
            scores - scores.logsumexp(-1, keepdim=True) - torch.log1p(-p.clamp_max(0.5))
        )
        rows = torch.arange(len(p))
        top = scores.argmax(-1)
        others = scores.clone()
        others[rows, top] = -torch.inf
        denom = others.logsumexp(-1)
        log_odds[rows, top] = scores[rows, top] - denom
        other_mean = others.softmax(-1).nan_to_num() @ v
        conditional[rows, top] = (v[top] - other_mean).square().sum(-1)
        return cls(q, p, conditional, log_odds)

    def loss(self, which, error):
        """Exact one-row perturbations against the original SDPA operator."""
        if which == 1:
            return self.p.square().sum(0) * error.square().sum(-1)
        delta = self.q @ error.T
        # p' - p = p(1-p)(exp(delta)-1)/(1+p(exp(delta)-1)).
        # Evaluate via log odds to avoid overflow for large logits.
        p = self.p
        shifted = (self.log_odds + delta).sigmoid()
        return ((shifted - p).square() * self.leverage).sum(0)


class PackedKV:
    def __init__(self, rows, tails, leading=False):
        self.leading = leading
        self.rows = rows
        self.tails = tails
        self.nbytes = sum(x.nbytes for x in (*rows.values(), *tails.values()))

    def read(self, layer):
        base = torch.stack([self.rows[layer, i].decode() for i in (0, 1)]).bfloat16()
        if layer in self.tails:
            parts = (base, self.tails[layer])
            return torch.cat(parts[::-1] if self.leading else parts, dim=1)
        return base

    def length(self, layer):
        row = self.rows[layer, 0]
        size = row.base.data.shape[0] if isinstance(row, Rotated) else row.shape[0]
        return size + (self.tails[layer].shape[1] if layer in self.tails else 0)

    def ranks(self):
        return [
            r.ids.numel() if getattr(r, "ids", None) is not None else 0
            for r in self.rows.values()
        ]


def _ranked(pairs, probes, budget, policy, bits, extra_bits, prior):
    """Apply a block of orthogonally addressed writes at the prompt boundary."""
    rows = {}
    offers = {}
    scores = []
    for layer, pair in pairs.items():
        obs = Observation.from_prefix(pair, probes[layer])
        for which, x in enumerate(pair.float()):
            key = layer, which
            base = Rotated(x, bits)
            candidate = base.propose(x, extra_bits)
            coarse = base.decode() - x
            fine = base.decode(candidate) - x
            energy = (coarse.square() - fine.square()).sum(1)
            if policy == "energy":
                gain = energy
            elif policy == "mass":
                gain = obs.p.sum(0)
            else:
                gain = obs.loss(which, coarse) - obs.loss(which, fine)
                if prior:
                    # A mixture with an isotropic distortion forecast. Keep
                    # the same overall scale across K and V for each source.
                    isotropic = (
                        energy * gain.clamp_min(0).sum() / energy.sum().clamp_min(1e-12)
                    )
                    gain = (1 - prior) * gain + prior * isotropic
            rows[key] = base
            offers[key] = candidate
            scores.append(gain)
    gains = torch.stack(scores)
    if not torch.isfinite(gains).all():
        raise FloatingPointError("nonfinite forecast")
    unit = next(iter(pairs.values())).shape[-1] * extra_bits // 8 + 2 + 4
    available = budget - sum(row.nbytes for row in rows.values())
    if available < 0:
        raise ValueError("base does not fit")
    total = min(available // unit, gains.numel())
    if policy == "fixed":
        quota, spill = divmod(total, len(rows))
        selected = [
            g.argsort(descending=True, stable=True)[: quota + (i < spill)]
            for i, g in enumerate(gains)
        ]
    else:
        # Stable lexicographic tie resolution. Nonpositive gain is optional.
        flat = gains.flatten()
        order = flat.argsort(descending=True, stable=True)[:total]
        order = order[flat[order] > 0]
        n = gains.shape[1]
        selected = [order[order // n == i] % n for i in range(len(rows))]
    for i, ((key, row), ids) in enumerate(zip(rows.items(), selected, strict=True)):
        ids = ids[gains[i, ids] > 0]
        row.retain(offers[key], ids.sort().values)
    return PackedKV(rows, {})


def _evict(pairs, probes, budget, policy):
    from .bolt import DenseKV

    n, d = next(iter(pairs.values())).shape[1:]
    size = min(n, budget // (len(pairs) * 2 * d * 2))
    if size < 1:
        raise ValueError("budget too small")
    retained = {}
    for layer, pair in pairs.items():
        if size == n:
            retained[layer] = pair.clone()
            continue
        if policy == "sinks":
            count = min(size, 4)
            index = torch.cat((torch.arange(count), torch.arange(n - size + count, n)))
        else:
            obs = Observation.from_prefix(pair, probes[layer])
            recent = min(size, probes[layer].shape[0])
            p = obs.p[:, : n - recent].sum(0)
            if policy == "snap":
                p = F.max_pool1d(
                    p[None, None], kernel_size=5, stride=1, padding=2
                ).flatten()
            ids = p.argsort(descending=True, stable=True)[: size - recent]
            index = torch.cat((ids.sort().values, torch.arange(n - recent, n)))
        # K already includes RoPE. No retained index is needed to query
        # an immutable past with a causal, unpruned continuation.
        retained[layer] = pair.index_select(1, index)
    return DenseKV(retained)


def _uniform(pairs, budget, policy, bits, group, leading):
    n, d = next(iter(pairs.values())).shape[1:]
    per_matrix = budget // (2 * len(pairs))
    rows, tails = {}, {}
    if policy == "page":
        if n % group:
            raise ValueError("choose a divisor of prefix length for page size")
        rank = min(d, group, per_matrix // ((n // group) * (group + d) * 2))
        if rank == 0:
            raise ValueError("no page rank fits")
        for layer, pair in pairs.items():
            for i, x in enumerate(pair.float()):
                rows[layer, i] = PageSVD(x, group, rank)
        return PackedKV(rows, tails)
    if policy == "kivi":
        if d % group:
            raise ValueError("group size must divide the head width")
        compressed = d * bits // 8 + d // group * 4
        metadata = 0
        multiple = group
    else:
        compressed = d * bits // 8 + 2
        metadata = 0 if policy == "turbo" else 4 * d
        multiple = 1
    room = per_matrix - metadata - compressed * n
    if room < 0:
        raise ValueError("requested precision does not fit")
    # Spend remaining bytes on an exact recent window.
    exact = min(n - 1, room // (2 * d - compressed))
    count = ((n - exact + multiple - 1) // multiple) * multiple
    if count > n:
        raise ValueError("unaligned prefix")
    for layer, pair in pairs.items():
        if count < n:
            tails[layer] = (
                pair[:, : n - count] if leading else pair[:, count:]
            ).clone()
        active = pair[:, n - count :] if leading else pair[:, :count]
        for which, x in enumerate(active.float()):
            if policy == "kivi":
                rows[layer, which] = Asymmetric(x, which == 0, bits, group)
            else:
                turbo = policy == "turbo"
                rows[layer, which] = Rotated(
                    x, bits, haar=turbo, center=not turbo, standardize=not turbo
                )
    return PackedKV(rows, tails, leading)


@torch.inference_mode()
def compress(
    pairs,
    probes,
    *,
    budget,
    policy="wigra",
    bits=2,
    extra_bits=2,
    group=64,
    prior=0.0,
    leading=False,
):
    """Encode equal-length [2, tokens, width] source pairs, using past queries.

    Budget includes all sequence-specific storage for the global prefix.
    Model parameters, local windows and exact suffix capacity are separate.
    """
    if not pairs or not 0 <= prior <= 1 or group < 1:
        raise ValueError("invalid cache arguments")
    shape = next(iter(pairs.values())).shape
    if (
        len(shape) != 3
        or shape[0] != 2
        or any(x.shape != shape or x.dtype != torch.bfloat16 for x in pairs.values())
    ):
        raise ValueError("expected equally sized BF16 pairs")
    if policy in ("wigra", "fixed", "mass", "energy"):
        result = _ranked(pairs, probes, budget, policy, bits, extra_bits, prior)
    elif policy in ("snap", "attention", "sinks"):
        result = _evict(pairs, probes, budget, policy)
    elif policy in ("kivi", "centered", "turbo", "page"):
        result = _uniform(pairs, budget, policy, bits, group, leading)
    else:
        raise ValueError("unknown compression method")
    if result.nbytes > budget:
        raise ValueError("compressed prefix exceeds budget")
    return result
