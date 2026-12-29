"""Check prefix prices against later reads with fixed queries and suffixes."""

import csv
import math
from itertools import product

import torch

from wigra.bolt import SOURCES, apply_rotary_pos_emb
from wigra.quant import rotate
from wigra_trellis.attention import gains
from wigra_trellis.balance import forecast, lower_bound

POLICIES = ("balanced", "locked", "prior_bal", "pooled", "constant")
LIMIT = 16


def _capture(module, destination):
    rotary = []

    def before(attention, args, kwargs):
        rotary[:] = kwargs["position_embeddings"]

    def after(norm, inputs, result):
        destination.append(apply_rotary_pos_emb(result, *rotary, unsqueeze_dim=2))
        rotary.clear()

    if module.scaling != 1.0:
        raise ValueError("expected unscaled global attention")
    return (
        module.register_forward_pre_hook(before, with_kwargs=True),
        module.q_norm.register_forward_hook(after),
    )


def _weights(q, tail, key):
    """Prefix and causal suffix probabilities for one source, in FP32."""
    batch, steps, heads, d = q.shape
    n = len(key)
    scores = q.reshape(batch * steps * heads, d) @ key.T
    live = q.reshape(batch, steps * heads, d) @ tail[0].mT
    valid = torch.ones(steps, steps, dtype=torch.bool).tril()
    live.view(batch, steps, heads, steps).masked_fill_(~valid[:, None, :], -torch.inf)
    joint = torch.cat([scores.view(batch, -1, n), live], dim=-1).softmax(-1)
    return joint[:, :, :n], joint[:, :, n:] @ tail[1]


def _attend(weights, value):
    prefix, suffix = weights
    return prefix.reshape(-1, len(value)) @ value + suffix.flatten(0, 1)


def _loss(reference, response):
    return float((reference - response).double().square().sum())


def _moves(current, target):
    """Changes needed to turn this field into the candidate."""
    a, b = current.long(), target.long()
    return (
        int((b - a).clamp_min(0).sum()),
        int((a - b).clamp_min(0).sum()),
        int(((a == 0) & (b > 0)).sum()),
        int(((a > 0) & (b == 0)).sum()),
    )


def _price(z, w, row, rate):
    """Reprice the stored widths, gains and decoded coefficients."""
    variance = row.scale.double().square()
    residual = torch.cat((rate.new_ones(1), 1 - rate.cumsum(0)))
    noise = residual[row.precision.long()]
    amount = z.square().double() @ variance
    sensitivity = w.double() @ (1 / variance)
    estimate = float((noise * amount * sensitivity).sum())
    decoded = rotate(row._coefficients(), False, True) / row.scale.float()
    realized = float((w.double() * (decoded.double() - z).square()).sum())
    return estimate, realized


class Diagnostic:
    """Collect only the five feasible field libraries for offline recombination."""

    def __init__(self, stream):
        self.stream = stream
        self.writer = None

    def start(self):
        self.query = {i: [] for i in SOURCES}
        self.tail = {}
        self.packets = {}

    def dense(self, cursor, model, ids):
        """Observe the reference trajectory without changing the model outputs."""
        hooks = []
        try:
            for layer in model.model.layers:
                attn = layer.self_attn
                if not attn.is_sliding:
                    i = min(attn.layer_idx, SOURCES[-1])
                    hooks.extend(_capture(attn, self.query[i]))
            result = cursor.hidden(model, ids)
        finally:
            for hook in hooks:
                hook.remove()
        if cursor.seen != cursor.limit or [len(v) for v in self.query.values()] != [
            1,
            1,
            5,
        ]:
            raise ValueError("incomplete dense trace")
        self.tail = {i: cursor.tail[i][:, :, 0].float() for i in SOURCES}
        return result

    def _fields(self, n, pairs, probes, fit):
        rate = gains(n).double()
        terms, errors, moves = {}, {}, {}
        a, w = [], []
        for i in SOURCES:
            pair = pairs[i]
            prices = forecast(
                pair, probes[i][-8:], [fit[i, j] for j in (0, 1)], True, 0.25, 4
            )
            for j, x in enumerate(pair.float()):
                ref = self.packets["balanced"].rows[i, j]
                z = ((x - ref.center) @ fit[i, j]["analysis"]).T.contiguous()
                z[:, :4] = 0
                a.append(z.square())
                w.append(prices[j])
                for name in POLICIES:
                    row = self.packets[name].rows[i, j]
                    if not torch.equal(ref.center, row.center):
                        raise ValueError("different feature frames")
                    k = i, j, name
                    moves[k] = _moves(row.precision, ref.precision)
                    terms[k], errors[k] = _price(z, w[-1], row, rate)
        planes = (1200 * n - 6 * (13 * 512 + 2 * n)) // (n // 8)
        lower = lower_bound(torch.stack(a), torch.stack(w), planes, rate, 0.9)
        return lower, terms, errors, moves

    @torch.inference_mode()
    def finish(self, index, unit, pairs, probes, fit):
        n = len(pairs[SOURCES[0]][0])
        lower, terms, errors, moves = self._fields(n, pairs, probes, fit)
        result = []
        for i in SOURCES:
            q = torch.cat(self.query[i], dim=2).float()
            tail = self.tail[i]
            k, v = pairs[i].float()
            ref = _attend(_weights(q, tail, k), v)
            strength = float(ref.double().square().sum())
            decoded = {m: self.packets[m].read(i).float() for m in POLICIES}
            for key, (km, _) in decoded.items():
                weights = _weights(q, tail, km)
                u = i, 0, key
                for value, (_, vm) in decoded.items():
                    t = i, 1, value
                    result.append(
                        {
                            "index": index,
                            "unit": unit,
                            "layer": i,
                            "key": key,
                            "value": value,
                            "bound": lower,
                            "prediction": terms[u] + terms[t],
                            "distortion": errors[u] + errors[t],
                            "read_error": _loss(ref, _attend(weights, vm)),
                            "read_energy": strength,
                            **dict(
                                zip(
                                    ("added", "removed", "entered", "exited"),
                                    (
                                        a + b
                                        for a, b in zip(moves[u], moves[t], strict=True)
                                    ),
                                    strict=True,
                                )
                            ),
                        }
                    )
        self.start()
        for row in result:
            if self.writer is None:
                self.writer = csv.DictWriter(
                    self.stream, list(row), lineterminator="\n"
                )
                self.writer.writeheader()
            self.writer.writerow(row)
        self.stream.flush()
        return result


def select(rows, bits, limit, metric):
    """Minimum total cost across the field library at a fixed plane cap."""
    if metric not in ("prediction", "distortion", "read_error"):
        raise ValueError("unknown diagnostic")
    costs = {(r["layer"], r["key"], r["value"]): r[metric] for r in rows}
    if len(rows) != len(costs) or len(costs) != len(SOURCES) * len(POLICIES) ** 2:
        raise ValueError("incomplete policy library")
    labels = {0: (0.0, ())}
    for i in SOURCES:
        next_layer = {}
        for k, v in product(POLICIES, repeat=2):
            extra = bits[i, 0, k] + bits[i, 1, v]
            loss = costs[i, k, v]
            if not math.isfinite(loss) or loss < 0 or extra < 0:
                raise ValueError("invalid cost or resource charge")
            for used, (total, path) in labels.items():
                size = used + extra
                if size <= limit:
                    candidate = total + loss, (*path, (i, k, v))
                    if size not in next_layer or candidate < next_layer[size]:
                        next_layer[size] = candidate
        labels = next_layer
    if not labels:
        raise ValueError("infeasible plane budget")
    return min(labels.values())
