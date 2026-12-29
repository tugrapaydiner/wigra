"""Allocate trellis-coded rank and precision for Bolt's global prefix."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from wigra.directions import BasisKV, allocate, sensitivity
from wigra.quant import rotate

from . import Trellis


@lru_cache(maxsize=4)
def gains(width):
    """Estimate marginal MSE reductions offline on standardized Gaussian rows."""
    rng = np.random.default_rng(2707)
    x = rng.normal(size=(512, width)).astype(np.float32)
    x /= np.sqrt(np.mean(x * x, axis=1, keepdims=True))
    distortion = [1.0]
    for b in range(1, 7):
        packet = Trellis.encode(x, b)
        error = packet.decode() - x
        distortion.append(np.mean(error**2, dtype=np.float64))
    change = -np.diff(distortion)
    if not (np.all(change > 0) and np.all(np.diff(change) < 0)):
        raise ArithmeticError("expected strictly decreasing positive gains")
    return torch.from_numpy(change)


@dataclass(frozen=True)
class Work:
    """Product bounds for coding and reconstruction, plus path-search counts."""

    products: int
    transitions: int
    comparisons: int
    read_products: int


def _path_counts(n, shapes):
    # Count each 16-row group at its padded width. A bridge replaces 32
    # symbols in every row. The DP evaluates 127 distinct squared errors
    # and 1,024 transitions at every site. A comparison selects each survivor.
    sites, comparisons = 0, 0
    for count, bits in shapes:
        batch = 16 * ((count + 15) // 16)
        states = 1 << (10 - bits)
        sites += batch * (n + 32)
        comparisons += batch * ((1024 - states) * (n + 32) + states - 1)
    return sites, comparisons


def _operations(n, d, fields, queries, shapes):
    sites, comparisons = _path_counts(n, shapes)
    frame = fields * n * d * d
    observe = queries * (4 * n * d + d * d + 24 * n + 16 * d + 128)
    extra = fields * d * max(0, d - n)  # synthesis norms for wide frames
    products = frame + observe + 24 * fields * n * d + extra + 127 * sites
    return Work(products, 1024 * sites, comparisons, frame + 4 * fields * n * d)


class _Strip:
    def __init__(self, synthesis, center, z, precision):
        self.shape = z.shape[::-1]
        self.center = center
        self.synthesis = synthesis
        self.precision = precision.contiguous().clone()
        self.groups = {}
        for bits in range(1, 7):
            x = z[self.precision == bits]
            if len(x):
                self.groups[bits] = Trellis.encode(rotate(x, False).numpy(), bits)
        self.nbytes = (
            center.nbytes
            + self.precision.nbytes
            + sum(g.nbytes for g in self.groups.values())
        )

    def _coefficients(self):
        z = torch.zeros(self.shape[::-1], dtype=torch.float32)
        for bits, packet in self.groups.items():
            z[self.precision == bits] = torch.from_numpy(packet.decode())
        return z

    def decode(self):
        z = rotate(self._coefficients(), False, True)
        return z.T @ self.synthesis + self.center

    def scores(self, q):
        """Move the feature transform to the query side of the product."""
        projected = (q @ self.synthesis.T) @ self._coefficients()
        return rotate(projected, False, True) + (q @ self.center.float())[:, None]

    def pool(self, p):
        """Move the token transform to the attention weights."""
        projected = rotate(p, False) @ self._coefficients().T
        return projected @ self.synthesis + p.sum(1, keepdim=True) * self.center


def _plan(pairs, probes, transform, budget, max_products, policy, reserve, mix, sinks):
    if not isinstance(budget, int) or not isinstance(max_products, int):
        raise TypeError("expected integer byte and product budgets")
    if not pairs or policy not in ("static", "energy", "prior", "causal"):
        raise ValueError("invalid projection policy or empty prefix")
    if not (0 <= reserve <= 1 and 0 <= mix <= 1):
        raise ValueError("expected reserve and mix in [0, 1]")
    if not isinstance(sinks, int):
        raise TypeError("expected an integer sink count")
    _, n, d = next(iter(pairs.values())).shape
    if n < 32 or n > 8192 or n & (n - 1) or not 0 <= sinks < n or not 1 <= d <= 65536:
        raise ValueError("invalid prefix dimensions")
    fields = 2 * len(pairs)
    overhead = fields * d * (5 + 2 * sinks)
    if budget < overhead:
        raise ValueError("insufficient payload budget")
    planes = min(fields * d * 6, (budget - overhead) // (n // 8))
    features, prices = {}, {}
    importance = []
    queries = 0
    for i, pair in pairs.items():
        if (
            pair.shape != (2, n, d)
            or pair.dtype != torch.bfloat16
            or pair.device.type != "cpu"
        ):
            raise ValueError("expected uniform BF16 CPU pairs")
        if policy == "causal":
            probe = probes[i]
            if (
                probe.ndim != 3
                or not 1 <= len(probe) <= n
                or probe.size(2) != d
                or not probe.size(1)
            ):
                raise ValueError("invalid observation window")
            queries += probe.shape[0] * probe.shape[1]
    if _operations(n, d, fields, queries, ()).products > max_products:
        raise ValueError("insufficient arithmetic budget for analysis")
    for i, pair in pairs.items():
        if policy == "causal":
            probe = probes[i]
            scores = sensitivity(pair, probe, transform[i, 0]["synthesis"], sinks)
        for j, x in enumerate(pair.float()):
            fit = transform[i, j]
            synth = fit["synthesis"]
            if synth.shape != (d, d) or fit["analysis"].shape != (d, d):
                raise ValueError("expected square transform matrices")
            center = x[sinks:].mean(0).half()
            z = ((x - center) @ fit["analysis"]).T.contiguous()
            z[:, :sinks] = 0
            features[i, j] = synth, center, z
            energy = fit["energy"] if policy == "static" else z.square().sum(1)
            if policy == "energy":
                price = synth.square().sum(1)
            else:
                price = fit.get("weight", fit["impact"])
                if policy == "causal":
                    relative = (
                        (64 / len(probe))
                        * scores[j]
                        / fit.get("reference", fit["impact"])
                    )
                    price = price * ((1 - mix) + mix * relative)
            prices[i, j] = price
            importance.append(energy * price)
    levels = allocate(torch.stack(importance), gains(n), planes, reserve=reserve)
    shapes = [(int((row == b).sum()), b) for row in levels for b in range(1, 7)]
    work = _operations(n, d, fields, queries, shapes)
    if work.products > max_products:
        raise ValueError("encoding exceeds arithmetic budget")
    return features, prices, levels, work, overhead, planes


@torch.inference_mode()
def project(
    pairs,
    probes,
    transform,
    *,
    budget,
    max_products,
    policy="causal",
    reserve=0.9,
    mix=0.25,
    sinks=4,
):
    """Encode a completed prefix.

    static fixes each width from training data. energy uses the unweighted
    squared norm in the original coordinates. prior prices that write with
    a calibrated read metric. causal updates it with observed prefix queries.
    The continuation is never used. Inputs use the Bolt CPU conventions.
    """
    setup = _plan(
        pairs, probes, transform, budget, max_products, policy, reserve, mix, sinks
    )
    features, _, levels, work, overhead, planes = setup
    _, n, d = next(iter(pairs.values())).shape
    fields = 2 * len(pairs)
    rows = {
        key: _Strip(*args, prec)
        for (key, args), prec in zip(features.items(), levels, strict=True)
    }
    exact = {i: kv[:, :sinks].clone() for i, kv in pairs.items()} if sinks else {}
    packet = BasisKV(rows, exact)
    packet.work = work
    active = int(torch.count_nonzero(levels))
    expected = overhead - (fields * d - active) * 2 + planes * (n // 8)
    if packet.nbytes != expected or packet.nbytes > budget:
        raise ArithmeticError("inconsistent payload")
    return packet


@torch.inference_mode()
def audit(
    pairs,
    probes,
    transform,
    *,
    budget,
    max_products,
    policy="causal",
    reserve=0.9,
    mix=0.25,
    sinks=4,
):
    """Offline circular-code bound and the deployed plan's loss interval.

    Use the same inputs as project. Both endpoints use weighted distortion
    in rotated coordinates at the fitted scales. The bit budget includes
    all reserved scales and tags. Width search is offline and its cost
    is outside the online product cap.
    """
    from .oracle import Certificate, certify, evaluate, frontier

    setup = _plan(
        pairs, probes, transform, budget, max_products, policy, reserve, mix, sinks
    )
    features, prices, levels, _, _, planes = setup
    _, n, d = next(iter(pairs.values())).shape
    tables = []
    for key, (_, _, z) in features.items():
        x = rotate(z, False).numpy()
        price = torch.as_tensor(prices[key], dtype=torch.float64).expand(d)
        tables.append(frontier(x, price.numpy()))
    widths = tuple(row.numpy().copy() for row in levels)
    deployed = evaluate(tables, widths)
    share, extra = divmod(int(planes * reserve), len(tables))
    floors = [share + (j < extra) for j in range(len(tables))]
    optimum = certify(tables, planes, floors=floors)
    # The lower relaxation permits every padding layout. Admit the
    # witness only if its padded groups meet the encoding allowance.
    count = 0
    if policy == "causal":
        count = sum(probes[i].shape[0] * probes[i].shape[1] for i in pairs)
    groups = [
        (np.count_nonzero(w == b), b) for w in optimum.witness for b in range(1, 7)
    ]
    work = _operations(n, d, len(tables), count, groups)
    if work.products > max_products or deployed[1] < optimum.upper:
        optimum = Certificate(optimum.lower, deployed[1], widths)
    return optimum, deployed
