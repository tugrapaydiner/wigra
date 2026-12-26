"""Rank and precision allocation for a completed block of attention memory."""

from functools import lru_cache

import numpy as np
import torch
from scipy.special import beta, betainc

from .cache import Observation, PackedKV
from .quant import Codes, book, rotate


@lru_cache(maxsize=8)
def reductions(n, upper):
    """Expected distortion reductions for successive bit-plane upgrades.

    The spherical model supplies a proxy for a signed Hadamard transform.
    The latter need not be Haar distributed.
    """
    losses = [1.0]
    a = (n - 1) / 2
    for bits in range(1, upper + 1):
        centers, cuts = book(n, bits)
        centers = centers.double().numpy()
        edges = np.r_[-1, cuts.double().numpy(), 1]
        cdf = 0.5 * (1 + np.sign(edges) * betainc(0.5, a, edges**2))
        tail = np.maximum(0, 1 - edges**2) ** a / (2 * a * beta(0.5, a))
        losses.append(
            1 + n * np.sum(centers**2 * np.diff(cdf) + 2 * centers * np.diff(tail))
        )
    gains = -np.diff(losses)
    if not np.all(gains > 0) or not np.all(np.diff(gains) < 0):
        raise ArithmeticError("non-concave precision curve")
    return torch.tensor(gains, dtype=torch.float64)


def allocate(importance, gains, capacity, *, fixed=False, reserve=0.0):
    """Select the best prefix of refinements for each component.

    One unit is one bit per token for one feature direction. The first
    unit admits a new rank. Further units refine the same outer product.
    """
    if not torch.isfinite(importance).all() or torch.any(importance < 0):
        raise ValueError("invalid importance")
    h, d = importance.shape
    if capacity < 0:
        raise ValueError("insufficient payload capacity")
    capacity = min(int(capacity), h * d * len(gains))
    marginal = importance[..., None].double() * gains
    if not 0 <= reserve <= 1:
        raise ValueError("invalid protected fraction")
    floor = capacity if fixed else int(capacity * reserve)
    if floor:
        quota, spill = divmod(floor, h)
        counts = torch.arange(h).lt(spill) + quota
        order = marginal.flatten(1).argsort(descending=True, stable=True)
        mask = order.argsort(1) < counts[:, None]
        # Mandatory upgrades are the highest value ones within each source.
        marginal.flatten(1).masked_fill_(mask, -torch.inf)
    else:
        mask = torch.zeros_like(marginal.flatten(), dtype=torch.bool)
    if floor < capacity:
        order = marginal.flatten().argsort(descending=True, stable=True)
        mask.view(-1)[order[: capacity - floor]] = True
    return mask.view_as(marginal).sum(2).byte()


class Directions:
    """Feature directions from a fixed transform, with bit-packed coefficients."""

    def __init__(self, n, synthesis, center, z, precision, limit):
        self.shape = (n, len(precision))
        self.synthesis = synthesis  # shared checkpoint calibration
        self.center = center
        self.precision = precision.contiguous().clone()
        self.groups = {}
        for b in range(1, limit + 1):
            rows = z[self.precision == b]
            if rows.shape[0]:
                self.groups[b] = Codes.encode(rotate(rows, False), b)

    @property
    def nbytes(self):
        return (
            self.center.nbytes
            + self.precision.nbytes
            + sum(v.nbytes for v in self.groups.values())
        )

    def decode(self):
        z = torch.zeros(self.shape[::-1], dtype=torch.float32)
        for b, codes in self.groups.items():
            z[self.precision == b] = codes.decode()
        return rotate(z, False, True).T @ self.synthesis + self.center

    def scores(self, q):
        """Compute Q K^T in the transform domain, including the mean."""
        features = q @ self.synthesis.T
        z = q.new_zeros((q.shape[0], self.shape[0]))
        for b, codes in self.groups.items():
            z += codes.decode(features[:, self.precision == b])
        return rotate(z, False, True) + (q @ self.center.float())[:, None]

    def pool(self, p):
        """Compute P V with a single forward transform per attention row."""
        rotated = rotate(p, False)
        features = p.new_zeros((p.shape[0], self.shape[1]))
        for b, codes in self.groups.items():
            features[:, self.precision == b] = codes.decode(rotated, transpose=True)
        return features @ self.synthesis + p.sum(1, keepdim=True) * self.center


class BasisKV(PackedKV):
    """The initial sink tokens are exact, followed by the compressed block."""

    def read(self, layer):
        x = torch.stack([self.rows[layer, i].decode() for i in (0, 1)]).bfloat16()
        if layer in self.tails:
            x[:, : self.tails[layer].shape[1]] = self.tails[layer]
        return x

    def attend(self, layer, query, key, value, mask):
        """Combine low-bit prefix, exact sinks and BF16 suffix in one softmax.

        Keys and values passed by the model are the exact continuation only.
        Prefix products accumulate in FP32 without rounding a reconstructed
        cache to BF16. This can change logits relative to the SDPA path.
        """
        b, h, t, d = query.shape
        q = query.float().reshape(-1, d)
        scores = self.rows[layer, 0].scores(q)
        n = scores.shape[1]
        exact = self.tails.get(layer)
        if exact is not None:
            sinks = exact.shape[1]
            scores[:, :sinks] = q @ exact[0].float().T
        recent = query.float() @ key.float().mT
        logits = torch.cat((scores.view(b, h, t, n), recent), dim=-1)
        prob = logits.masked_fill_(~mask, -torch.inf).softmax(-1)
        weights = prob[..., :n].reshape(-1, n).contiguous()
        context = prob[..., n:] @ value.float()
        if exact is not None:
            context += (weights[:, :sinks] @ exact[1].float()).view(b, h, t, d)
            weights[:, :sinks] = 0
        context += self.rows[layer, 1].pool(weights).view(b, h, t, d)
        return context.transpose(1, 2).to(query.dtype).contiguous()

    def length(self, layer):
        return self.rows[layer, 0].shape[0]

    def ranks(self):
        return [int(torch.count_nonzero(row.precision)) for row in self.rows.values()]


def sensitivity(pair, q, synthesis, sinks, shape=None):
    """First-order white-noise forecast, using the shared source's consumers."""
    obs = Observation.from_prefix(pair, q)
    p = obs.p[:, sinks:]
    partial = p.square() * (1 - p).square() * obs.leverage[:, sinks:]
    row_variance = partial.sum(1)
    # One calibrated coefficient perturbs the key by its synthesis row.
    direction = (obs.q @ synthesis.T).square()
    key = row_variance @ direction
    # The value transform is orthonormal in the smoothed output metric.
    value = p.square().sum().expand_as(key)
    if shape is not None:
        shape.extend([partial.T @ direction, p.square().sum(0)[:, None]])
    return key, value


@torch.inference_mode()
def project(
    pairs,
    probes,
    transform,
    *,
    budget,
    policy="prospective",
    mix=0.25,
    sinks=4,
    upper=6,
    downstream=False,
    reserve=0.0,
    shaping=None,
):
    """Encode all global KV matrices under a single data-dependent budget."""
    n, d = next(iter(pairs.values())).shape[1:]
    if (n & (n - 1)) or n < 8 or n > 65536 or not 0 <= sinks < n:
        raise ValueError("expected a power-of-two prefix and a valid sink count")
    if not 0 <= mix <= 1 or not 1 <= upper <= 6:
        raise ValueError("invalid forecast mixture or precision cap")
    if policy not in ("prospective", "fixed", "static", "energy", "prior", "uniform"):
        raise ValueError("unknown projection policy")
    # Each direction reserves a precision tag, a FP16 norm and one FP16
    # component of the centering vector, even if its rank is ultimately zero.
    exact = {i: pair[:, :sinks].clone() for i, pair in pairs.items()} if sinks else {}
    available = budget - sum(x.nbytes for x in exact.values()) - 2 * len(pairs) * d * 5
    limit = available // (n // 8)
    features, importance = {}, []
    sensitivity_map = [] if shaping is not None else None
    for layer, pair in pairs.items():
        if pair.shape != (2, n, d) or pair.dtype != torch.bfloat16:
            raise ValueError("expected equally sized BF16 pairs")
        if policy in ("prospective", "fixed") or shaping is not None:
            w = probes[layer].shape[0]
            slopes = sensitivity(
                pair,
                probes[layer],
                transform[layer, 0]["synthesis"],
                sinks,
                sensitivity_map,
            )
        for j, x in enumerate(pair.float()):
            key = layer, j
            basis = transform[key]
            center = x[sinks:].mean(0).half()
            z = ((x - center) @ basis["analysis"]).T.contiguous()
            z[:, :sinks] = 0
            features[key] = (basis["synthesis"], center, z)
            prior = basis["impact"]
            cost = z.square().sum(1)
            if policy == "energy":
                cost *= basis["synthesis"].square().sum(1)
            elif policy == "static":
                cost = basis["energy"] * prior
            elif policy in ("prior", "uniform"):
                cost *= prior
            else:
                cost *= (1 - mix) * prior + mix * (64 / w) * slopes[j]
            if downstream:
                cost *= basis["response"] / prior
            importance.append(cost)
    levels = allocate(
        torch.stack(importance),
        reductions(n, upper),
        limit,
        fixed=policy == "fixed",
        reserve=reserve,
    )
    if policy == "uniform":
        levels.fill_(min(upper, limit // levels.numel()))
    rows = {
        key: Directions(n, *features[key], bits, upper)
        for key, bits in zip(features, levels, strict=True)
    }
    if sensitivity_map is not None:
        from .shaping import refine, weights

        for (key, row), power in zip(rows.items(), sensitivity_map, strict=True):
            penalty = weights(power, shaping, n, sinks).expand(d, n)
            z = features[key][2]
            for b, codes in row.groups.items():
                ids = row.precision == b
                row.groups[b] = refine(codes, z[ids], penalty[ids])
    packed = BasisKV(rows, exact)
    if packed.nbytes > budget:
        raise ArithmeticError("basis payload exceeds budget")
    return packed
