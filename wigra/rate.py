"""Rate-distortion controls for a single completed cache prefix."""

import numpy as np
import torch
import torch.nn.functional as F

from .cache import Observation
from .quant import pack, unpack

LEVELS = (0, 2, 4, 8, 16)


def rates(d):
    """Bytes per row, excluding a common one-byte precision tag."""
    return np.array([0, 4 + (d + 7) // 8 * 2, 4 + (d + 7) // 8 * 4, 4 + d, 2 * d])


def choose(weight, distortion, cost, room):
    """Feasible side of a Lagrange search followed by residual upgrades."""
    if room < 0 or cost[0] != 0:
        raise ValueError("infeasible bits")
    loss = np.outer(np.asarray(weight, np.float64), distortion)
    if not np.all(np.isfinite(loss)) or np.any(loss < 0):
        raise ValueError("expected finite nonnegative costs")
    rows = np.arange(len(weight))
    lo, hi = 0.0, float(loss.max()) + 1
    # Larger prices monotonically reduce the selected total size.
    for _ in range(52):
        price = (lo + hi) / 2
        option = (loss + price * cost).argmin(1)
        if cost[option].sum() > room:
            lo = price
        else:
            hi = price
    best = (loss + hi * cost).argmin(1)
    extra = room - int(cost[best].sum())
    # The price can tie many rows (e.g. uniform attention). Resolve
    # these ties by decreasing improvement per additional byte.
    while extra > 0:
        delta = cost - cost[best, None]
        gain = loss[rows, best, None] - loss
        price = np.divide(
            gain, delta, out=np.zeros_like(loss), where=(delta > 0) & (delta <= extra)
        )
        move = price.argmax(1)
        score = price[rows, move]
        if not score.max() > 0:
            break
        for i in np.argsort(-score, kind="stable"):
            if score[i] <= 0:
                break
            change = delta[i, move[i]]
            if change <= extra:
                best[i] = move[i]
                extra -= change
    if cost[best].sum() > room:
        raise ArithmeticError("rate constraint violated")
    return torch.from_numpy(np.array(LEVELS, np.uint8)[best])


def uniform(x, b):
    lo, hi = torch.aminmax(x, dim=1, keepdim=True)
    step = ((hi - lo) / ((1 << b) - 1)).half()
    codes = ((x - lo) / step.float().clamp_min(1e-12)).round()
    return codes.clamp_(0, (1 << b) - 1).byte(), lo.half(), step


class Stripes:
    """Mixed-precision rows. Deletions are recovered from the precision map."""

    def __init__(self, x, weight, budget):
        self.width = x.shape[1]
        room = budget - len(x)
        dist = [1.0]
        for b in LEVELS[1:-1]:
            codes, lo, step = uniform(x, b)
            error = (x - (codes * step.float() + lo.float())).square().sum()
            dist.append(float(error / x.square().sum().clamp_min(1e-20)))
        dist.append(0.0)
        self.tags = choose(weight.numpy(), dist, rates(self.width), room)
        self.groups = {}
        self.nbytes = self.tags.nbytes
        for b in LEVELS[1:]:
            rows = x[self.tags == b]
            if not len(rows):
                continue
            if b == 16:
                data = (rows.bfloat16(),)
            else:
                codes, lo, step = uniform(rows, b)
                if b < 8:
                    codes = pack(F.pad(codes, (0, -self.width % 8)), b)
                data = (codes, lo, step)
            self.groups[b] = data
            self.nbytes += sum(t.nbytes for t in data)
        if self.nbytes > budget:
            raise ArithmeticError("precision map exceeds budget")

    def decode(self):
        out = torch.zeros((len(self.tags), self.width), dtype=torch.bfloat16)
        for b, parts in self.groups.items():
            if b == 16:
                rows = parts[0]
            else:
                codes, lo, step = parts
                if b < 8:
                    codes = unpack(codes, b)[:, : self.width]
                rows = (codes * step.float() + lo.float()).bfloat16()
            out[self.tags == b] = rows
        return out


class RateKV:
    """RDKV adaptation (arXiv:2605.08317, Algorithm 1).

    Use prefix-specific measured NMSE tables, budget for all tags, scales
    and padding, and retain the model's native BF16 for exact rows.
    """

    def __init__(self, pairs, probes, budget):
        per = budget // (2 * len(pairs))
        self.rows = {}
        self.nbytes = 0
        for i, pair in pairs.items():
            obs = Observation.from_prefix(pair, probes[i])
            k, v = pair.float()
            mass = F.avg_pool1d(obs.p.sum(0)[None, None], 5, 1, 2).flatten()
            values = Stripes(v, mass, per)
            kept = values.tags != 0
            if not kept.any():
                raise ValueError("no tokens retained")
            scores = k.norm(dim=0) * obs.q.norm(dim=0)
            keys = Stripes(k[kept].T.contiguous(), scores, per)
            self.rows[i] = keys, values
            self.nbytes += keys.nbytes + values.nbytes
        if self.nbytes > budget:
            raise ArithmeticError("rate allocation exceeds budget")

    def read(self, layer):
        k, v = self.rows[layer]
        return torch.stack((k.decode().T, v.decode()[v.tags != 0]))

    def length(self, layer):
        return self.rows[layer][0].width
