"""Query-weighted pre-RoPE pair coding for Bolt, adapted from DEFECT."""

from dataclasses import dataclass

import numpy as np
import torch
from _wigra_pairs import assign
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

from wigra.bolt import SOURCES, prefill
from wigra.quant import pack, unpack

WIDTHS = (1, 2, 4, 8)
CHANNELS = 512
PAIRS = CHANNELS // 2


def allocation(cost, bits):
    """Exact assignment at a specified sum of bits per token over all pairs."""
    c = np.asarray(cost, dtype=np.float64)
    if (
        c.ndim != 2
        or c.shape[1] != len(WIDTHS)
        or not len(c)
        or not isinstance(bits, int)
        or not len(c) <= bits <= max(WIDTHS) * len(c)
        or not np.all(np.isfinite(c) & (c >= 0))
    ):
        raise ValueError("expected finite pair costs and a feasible total width")
    plan = np.zeros((len(c), bits + 1), dtype=np.uint8)
    previous = np.full(bits + 1, np.inf)
    previous[0] = 0
    for i, row in enumerate(c):
        target = np.full_like(previous, np.inf)
        for b, price in zip(WIDTHS, row, strict=True):
            if b > bits:
                break
            alt = previous[:-b] + price
            better = alt < target[b:]
            plan[i, b:][better] = b
            np.minimum(target[b:], alt, out=target[b:])
        previous = target
    if not np.isfinite(previous[bits]):
        raise ValueError("infeasible total width")
    widths = np.empty(len(c), np.uint8)
    for i in reversed(range(len(c))):
        widths[i] = plan[i, bits]
        bits -= int(widths[i])
    if bits or not widths.all():
        raise ArithmeticError("invalid width assignment")
    return widths


@torch.inference_mode()
def capture(model, ids, observe=8):
    """Dense prefill and unrotated key inputs to the pair encoder."""
    keys = {}
    hooks = []
    try:
        for source in SOURCES:
            attn = model.model.layers[source].self_attn

            def record(module, inputs, y, i=source):
                if y.shape != (1, len(ids), 1, CHANNELS) or i in keys:
                    raise ValueError("unexpected key source")
                keys[i] = y[0, :, 0].clone()

            hooks.append(attn.k_norm.register_forward_hook(record))
        prefix, queries = prefill(model, ids, observe)
    finally:
        for hook in hooks:
            hook.remove()
    if tuple(keys) != SOURCES:
        raise ValueError("incomplete prefix")
    return prefix, queries, keys


@dataclass(frozen=True)
class Band:
    bits: int
    index: torch.Tensor
    centers: torch.Tensor

    @property
    def nbytes(self):
        return self.index.nbytes + self.centers.nbytes

    def encode(self, points):
        data = points.index_select(0, self.index)
        code = torch.from_numpy(assign(data.numpy(), self.centers.numpy()))
        return code if self.bits == 8 else pack(code, self.bits)

    def decode(self, codes):
        code = codes if self.bits == 8 else unpack(codes, self.bits)
        return self.centers[torch.arange(len(code))[:, None], code.long()]


class ValueGroups:
    """Token-major INT2 groups with two FP8 metadata bytes per group."""

    def __init__(self, v, group):
        a = v.float().view(len(v), -1, group)
        z, hi = torch.aminmax(a, dim=2, keepdim=True)
        s = ((hi - z) / 3).clamp_min(1e-6)
        ids = ((a - z) / s).round().clamp_(0, 3).byte()
        self.data = pack(ids.flatten(1), 2)
        self.scale = s.to(torch.float8_e4m3fnuz)
        self.zero = z.to(torch.float8_e4m3fnuz)
        if not (
            self.scale.float().isfinite().all() and self.zero.float().isfinite().all()
        ):
            raise FloatingPointError("FP8 overflow in value groups")
        self.nbytes = self.data.nbytes + self.scale.nbytes + self.zero.nbytes

    def decode(self):
        labels = unpack(self.data, 2).float()
        groups = labels.view(len(labels), self.scale.size(1), -1)
        return (groups * self.scale.float() + self.zero.float()).flatten(1).bfloat16()


class PairCache:
    def __init__(self, plan, rotary, pairs, keys):
        self.plan = plan
        self.rotary = rotary
        self.labels = {}
        self.values = {}
        self.exact = {}
        self.nbytes = 0
        lo, hi = plan.sinks, plan.length - plan.recent
        for i in SOURCES:
            pair, key = pairs[i], keys[i]
            if (
                pair.shape != (2, plan.length, CHANNELS)
                or key.shape != pair.shape[1:]
                or pair.dtype != torch.bfloat16
                or key.dtype != torch.bfloat16
                or key.device.type != "cpu"
                or pair.device.type != "cpu"
            ):
                raise ValueError("expected equally sized BF16 Bolt inputs")
            points = (
                key[lo:hi].float().reshape(-1, 2, PAIRS).permute(2, 0, 1).contiguous()
            )
            code = [b.encode(points) for b in plan.bands[i]]
            self.labels[i] = code
            self.values[i] = ValueGroups(pair[1, lo:hi], plan.group)
            self.exact[i] = torch.cat((pair[:, :lo], pair[:, hi:]), dim=1)
            self.nbytes += (
                sum(x.nbytes for x in code)
                + self.values[i].nbytes
                + self.exact[i].nbytes
            )
        if self.nbytes != plan.nbytes:
            raise ArithmeticError("packed pair cache has unexpected size")

    def length(self, layer):
        return self.plan.length

    def read(self, layer):
        plan = self.plan
        lo, hi = plan.sinks, plan.length - plan.recent
        samples = torch.empty((PAIRS, hi - lo, 2), dtype=torch.float32)
        for b, labels in zip(plan.bands[layer], self.labels[layer], strict=True):
            samples.index_copy_(0, b.index, b.decode(labels))
        key = samples.permute(1, 2, 0).reshape(1, -1, 1, CHANNELS).bfloat16()
        positions = torch.arange(lo, hi)[None]
        cos, sin = self.rotary(key, positions, "full_attention")
        key = apply_rotary_pos_emb(key, cos, sin, unsqueeze_dim=2)[0, :, 0]
        middle = torch.stack((key, self.values[layer].decode()))
        exact = self.exact[layer]
        return torch.cat((exact[:, :lo], middle, exact[:, lo:]), dim=1)


class PairPlan:
    """The label layout and selected centers are shared by all prompts."""

    def __init__(
        self,
        stats,
        length,
        *,
        budget,
        max_products,
        group=64,
        sinks=32,
        recent=40,
        key_bits=2.0,
    ):
        if not all(
            isinstance(x, int)
            for x in (length, budget, max_products, group, sinks, recent)
        ):
            raise TypeError("expected integer dimensions and limits")
        n = length - sinks - recent
        if min(sinks, recent) < 0 or n <= 0 or n % 8 or group not in (16, 32, 64):
            raise ValueError("invalid protected ranges or value group")
        count = len(SOURCES) * PAIRS
        if not 1.5 <= key_bits <= 3:
            raise ValueError("expected a key rate between 1.5 and 3")
        bits = round(key_bits * 2 * count)
        self.length, self.group, self.sinks, self.recent = length, group, sinks, recent
        dense = 4 * (sinks + recent) * len(SOURCES) * CHANNELS
        values = n * len(SOURCES) * (CHANNELS // 4 + 2 * (CHANNELS // group))
        self.nbytes = dense + values + n // 8 * bits
        if self.nbytes > budget:
            raise ValueError("pair cache exceeds byte budget")
        if stats["energy"].shape != (len(SOURCES), PAIRS) or stats["errors"].shape != (
            len(SOURCES),
            PAIRS,
            len(WIDTHS),
        ):
            raise ValueError("invalid pair calibration dimensions")
        for key in ("energy", "errors"):
            a = stats[key]
            if a.device.type != "cpu" or not torch.all(a.isfinite() & (a >= 0)):
                raise ValueError("invalid pair sensitivity or distortion")
        costs = stats["errors"].double() * stats["energy"].double()[..., None] * 0.5
        widths = allocation(costs.reshape(-1, len(WIDTHS)).numpy(), bits)
        if widths.size != count:
            raise ValueError("unexpected pair counts")
        # Two squared coordinate differences per candidate. The remaining
        # allowance covers INT2 group quantization and scaling.
        centers = int((1 << widths.astype(np.int64)).sum())
        fields = len(SOURCES) * CHANNELS
        self.products = 2 * n * centers + 6 * n * fields
        self.read_products = 6 * n * fields
        if self.products > max_products:
            raise ValueError("pair encoder exceeds product budget")
        self.bands = {i: [] for i in SOURCES}
        for row, source in enumerate(SOURCES):
            for b in WIDTHS:
                ids = np.flatnonzero(widths.reshape(-1, PAIRS)[row] == b)
                if len(ids):
                    index = torch.from_numpy(ids)
                    table = stats["centers"][b][row].index_select(0, index).contiguous()
                    if (
                        table.shape != (len(ids), 1 << b, 2)
                        or table.dtype != torch.float32
                        or table.device.type != "cpu"
                        or not table.isfinite().all()
                    ):
                        raise ValueError("unexpected pair codebook")
                    self.bands[source].append(Band(b, index, table))
        self.config_bytes = sum(
            b.nbytes for group in self.bands.values() for b in group
        )

    @torch.inference_mode()
    def encode(self, model, pairs, keys):
        return PairCache(self, model.model.rotary_emb, pairs, keys)
