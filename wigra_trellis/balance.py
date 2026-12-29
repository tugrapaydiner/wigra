"""Balance token precision and feature rank with a fixed trellis payload."""

from dataclasses import dataclass

import torch

from wigra.directions import BasisKV, allocate, sensitivity
from wigra.quant import rotate
from wigra_trellis.attention import Work, _operations, _Strip, gains


def _mv(a, x):
    return (a @ x.unsqueeze(-1)).squeeze(-1)


@dataclass
class Balance:
    """A feasible plan with per-row energies and prices for the next update."""

    gain: torch.Tensor
    levels: torch.Tensor
    energy: torch.Tensor
    price: torch.Tensor
    noise: torch.Tensor
    loss: torch.Tensor


def optimum(a, w, scale, planes, rate, reserve, *, locked=None):
    """Price a gain vector, optimizing widths unless the control fixes them."""
    variance = scale.double().square()
    amplitude = _mv(a, variance)
    sensitivity = _mv(w, 1 / variance)
    cost = amplitude * sensitivity
    levels = allocate(cost, rate, planes, reserve=reserve) if locked is None else locked
    distortion = torch.cat((rate.new_ones(1), 1.0 - rate.cumsum(0)))
    noise = distortion[levels.long()]
    loss = (cost * noise).sum()
    if not torch.isfinite(loss) or torch.min(noise) <= 0:
        raise ArithmeticError("invalid distortion model")
    return Balance(scale, levels, amplitude, sensitivity, noise, loss)


def propose(a, w, plan):
    """Minimize a separable upper bound and round the proposal to FP16."""
    variance = plan.gain.double().square()
    left = _mv(a.mT, plan.noise * plan.price) * variance
    right = _mv(w.mT, plan.noise * plan.energy) / variance
    ratio = (right.clamp_min(1.0e-35) / left.clamp_min(1.0e-35)).pow(0.125)
    return (plan.gain.double() * ratio).clamp(0.25, 4.0).half()


def _objective(a, w, planes, rate, reserve):
    if a.ndim != 3 or w.shape != a.shape or not a.numel():
        raise ValueError("expected field by direction by position arrays")
    if not (
        isinstance(planes, int)
        and rate.ndim == 1
        and len(rate)
        and 0 <= planes <= a.shape[0] * a.shape[1] * len(rate)
        and 0 <= reserve <= 1
    ):
        raise ValueError("invalid plane budget")
    if any(
        v.device.type != "cpu" or not torch.isfinite(v).all() or (v < 0).any()
        for v in (a, w, rate)
    ):
        raise ValueError("expected nonnegative finite CPU inputs")
    if (rate <= 0).any() or (rate[1:] >= rate[:-1]).any() or rate.double().sum() >= 1:
        raise ValueError(
            "expected strictly decreasing gains and positive residual variance"
        )


def lower_bound(a, w, planes, rate, reserve):
    """Offline lower bound over widths and positive gains for the same surrogate.

    Inputs are squared coefficients and per-position prices with shape
    [fields, directions, tokens]. The relaxation allows different token
    gains for each direction. These diagnostics are outside the codec.
    """
    _objective(a, w, planes, rate, reserve)
    price = (a.double() * w.double()).sqrt().sum(-1).square()
    widths = allocate(price, rate.double(), planes, reserve=reserve)
    noise = torch.cat((rate.new_ones(1).double(), 1.0 - rate.double().cumsum(0)))
    return float((price * noise[widths.long()]).sum())


def solve(a, w, planes, rate, reserve, steps, *, fixed_cost=None):
    """Alternate exact width updates and monotone rounded gain proposals."""
    _objective(a, w, planes, rate, reserve)
    if not isinstance(steps, int) or not 0 <= steps <= 4:
        raise ValueError("invalid step limit")
    rate = rate.double()
    locked = None
    if fixed_cost is not None:
        if fixed_cost.shape != a.shape[:-1] or fixed_cost.device.type != "cpu":
            raise ValueError("expected a static cost per field and direction")
        locked = allocate(fixed_cost, rate, planes, reserve=reserve)
    x = a.double()
    y = w.double()
    initial = torch.ones_like(x[:, 0, :], dtype=torch.float16)
    state = optimum(x, y, initial, planes, rate, reserve, locked=locked)
    for _ in range(steps):
        gain = propose(x, y, state)
        candidate = optimum(x, y, gain, planes, rate, reserve, locked=locked)
        if candidate.loss >= state.loss:
            break
        state = candidate
    return state


class Balanced(_Strip):
    def __init__(self, synthesis, center, z, precision, scale):
        super().__init__(synthesis, center, z * scale.float(), precision)
        self.scale = scale.contiguous().clone()
        self.nbytes += self.scale.nbytes

    def decode(self):
        z = rotate(self._coefficients(), False, True)
        return (z / self.scale.float()).T @ self.synthesis + self.center

    def scores(self, q):
        projected = (q @ self.synthesis.T) @ self._coefficients()
        z = rotate(projected, False, True) / self.scale.float()
        return z + (q @ self.center.float())[:, None]

    def pool(self, p):
        projected = rotate(p / self.scale.float(), False) @ self._coefficients().T
        return projected @ self.synthesis + p.sum(1, keepdim=True) * self.center


def forecast(pair, probe, fit, live, mix, sinks):
    """Distribute directional sensitivity over non-sink positions."""
    n, d = pair.shape[1:]
    maps = []
    if live:
        sensitivity(pair, probe, fit[0]["synthesis"], sinks, maps)
    result = []
    for j, row in enumerate(fit):
        weight = row["weight"]
        rel = torch.full((d, n), 1.0 / (n - sinks), dtype=torch.float32)
        rel[:, :sinks] = 0
        if live:
            observed = maps[j].T * (64 / len(probe))
            ref = torch.as_tensor(row["reference"]).reshape(-1, 1)
            rel[:, sinks:] = (1.0 - mix) * rel[:, sinks:] + mix * observed / ref
        result.append(weight[:, None] * rel)
    return result


def work(n, d, fields, queries, steps, shapes, *, locked=False):
    base = _operations(n, d, fields, queries, shapes)
    extra = queries * (n * d + 8 * d + 8 * n)
    if locked:
        extra += 8 * fields * d
    extra += fields * (
        (18 + 8 * steps) * d * n + 16 * n * (1 + steps) + (24 + 16 * steps) * d
    )
    return Work(
        base.products + extra,
        base.transitions,
        base.comparisons,
        base.read_products + fields * n * d,
    )


@torch.inference_mode()
def balance(
    pairs,
    probes,
    fit,
    *,
    budget,
    max_products,
    policy="causal",
    reserve=0.9,
    mix=0.25,
    sinks=4,
    steps=2,
):
    """Encode a prefix under global storage and product limits.

    causal uses a live directional and position map. pooled averages
    the map over positions, prior removes live probes, and constant
    fixes the token gains at one. Locked fixes the widths at their training
    allocation while allowing the same live token weighting. Every variant
    pays for the gain array.
    Probes must be drawn from the prefix. Use the calibrated directional
    matrices, weights and references returned by bench.curvature.
    """
    if not all(isinstance(x, int) for x in (budget, max_products, sinks)):
        raise TypeError("expected integer budgets and sink count")
    if policy not in ("causal", "prior", "pooled", "constant", "locked"):
        raise ValueError("unknown balancing policy")
    if not (
        0 <= mix <= 1
        and 0 <= reserve <= 1
        and isinstance(steps, int)
        and 0 <= steps <= 4
    ):
        raise ValueError("invalid control coefficient")
    live = policy != "prior"
    locked = policy == "locked"
    if not pairs:
        raise ValueError("empty prefix")
    _, n, d = next(iter(pairs.values())).shape
    if n < 32 or n > 8192 or n & (n - 1) or d < 1 or not 0 <= sinks < n:
        raise ValueError("invalid cache dimensions")
    fields = 2 * len(pairs)
    overhead = fields * (d * (5 + 2 * sinks) + 2 * n)
    planes = min(fields * d * 6, (budget - overhead) // (n // 8))
    if planes < 0:
        raise ValueError("insufficient byte budget")
    features = {}
    weights = []
    queries = 0
    for i, pair in pairs.items():
        if (
            pair.shape != (2, n, d)
            or pair.device.type != "cpu"
            or pair.dtype != torch.bfloat16
        ):
            raise ValueError("invalid prefix tensor")
        for j in (0, 1):
            field = fit[i, j]
            if (
                any(
                    field[k].shape != (d, d)
                    or field[k].dtype != torch.float32
                    or field[k].device.type != "cpu"
                    for k in ("analysis", "synthesis")
                )
                or field["weight"].shape != (d,)
                or torch.as_tensor(field["reference"]).numel() not in (1, d)
            ):
                raise ValueError("invalid fitted field")
        probe = probes[i] if live else None
        if live:
            if (
                probe.ndim != 3
                or probe.dtype != torch.float32
                or probe.device.type != "cpu"
                or not 1 <= len(probe) <= n
                or not probe.shape[1]
                or probe.shape[-1] != d
            ):
                raise ValueError("expected a prefix query window")
            queries += probe.shape[0] * probe.shape[1]
    if work(n, d, fields, queries, steps, [], locked=locked).products > max_products:
        raise ValueError("controller exceeds product budget")
    for i, pair in pairs.items():
        probe = probes[i] if live else None
        maps = forecast(pair, probe, [fit[i, j] for j in (0, 1)], live, mix, sinks)
        for j, x in enumerate(pair.float()):
            row = fit[i, j]
            center = x[sinks:].mean(0).half()
            z = ((x - center) @ row["analysis"]).T.contiguous()
            z[:, :sinks] = 0
            features[i, j] = row["synthesis"], center, z
            if policy == "pooled":
                maps[j][:, sinks:] = maps[j][:, sinks:].mean(1, keepdim=True)
            weights.append(maps[j])
    a = torch.stack([u[2].square() for u in features.values()])
    w = torch.stack(weights)
    fixed_cost = None
    if locked:
        fixed_cost = torch.stack(
            [fit[key]["energy"] * fit[key]["weight"] for key in features]
        )
    result = solve(
        a,
        w,
        planes,
        gains(n),
        reserve,
        0 if policy == "constant" else steps,
        fixed_cost=fixed_cost,
    )
    levels = result.levels
    shapes = [(int((row == b).sum()), b) for row in levels for b in range(1, 7)]
    charge = work(n, d, fields, queries, steps, shapes, locked=locked)
    if charge.products > max_products:
        raise ValueError("encoding exceeds product budget")
    rows = {
        key: Balanced(*args, b, s)
        for (key, args), b, s in zip(features.items(), levels, result.gain, strict=True)
    }
    exact = {i: pair[:, :sinks].clone() for i, pair in pairs.items()} if sinks else {}
    packet = BasisKV(rows, exact)
    packet.work = charge
    expected = overhead - 2 * int((levels == 0).sum()) + planes * (n // 8)
    if packet.nbytes != expected or expected > budget:
        raise ArithmeticError("invalid payload")
    return packet
