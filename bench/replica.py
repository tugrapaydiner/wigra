"""Independent NumPy implementation of the INT8 residual recurrence.

This path uses double-precision arithmetic, batched symmetric eigensolves
or half-angle rotations, and a heap of feasible removals. Only the input weights,
frame, forecasts
and state budget are shared with the native operator.
"""

import heapq
import math

import numpy as np


def encode(a, unit=False):
    tmp = np.abs(a)
    if tmp.dtype.kind != "f":
        tmp = tmp.astype(np.float64)
    scale = tmp.max(-1, keepdims=True) / 127
    np.divide(a, np.maximum(scale, 1.0e-30), out=tmp)
    np.rint(tmp, out=tmp)
    np.clip(tmp, -127, 127, out=tmp)
    codes = tmp.astype(np.int8)
    if unit:
        norm2 = np.einsum("...i,...i->...", tmp, tmp, dtype=np.float64)
        scale = 1.0 / np.maximum(np.sqrt(norm2)[..., None], 1.0)
    return codes, scale.astype(np.float32)


def decode(packet):
    decoded = packet[0].astype(np.float64)
    decoded *= packet[1].astype(np.float64)
    return decoded


def solve(count, first, second, capacity, maximum, deferred=None):
    """Merge per-head chains without sorting the complete set of marginals."""
    drop = (count > maximum).astype(np.int32)
    if deferred is None:
        deferred = np.zeros(len(count), bool)
    queue = []
    for j in range(len(count)):
        price = (second if drop[j] else first)[j]
        if math.isfinite(price):
            heapq.heappush(queue, (deferred[j], price, j))
    for _ in range(int((count - drop).sum() - capacity)):
        _, _, idx = heapq.heappop(queue)
        drop[idx] += 1
        if drop[idx] == 1 and math.isfinite(second[idx]):
            heapq.heappush(queue, (deferred[idx], second[idx], idx))
    return drop


class Replica:
    def __init__(
        self,
        frame,
        metric,
        core,
        budget,
        *,
        quotas=None,
        transfer=True,
        compact=False,
        forecast=None,
        pivots=1,
        ordered=False,
    ):
        self.ordered = ordered
        self.pivots = pivots
        self.frame = frame.astype(np.float64)
        if compact:
            # Derive the QR vectors independently by unblocked reflections.
            work = self.frame[:, :core].transpose(0, 2, 1).copy()
            vectors = np.zeros_like(self.frame[:, :core])
            for col in range(core):
                x = work[:, col:, col]
                beta = -np.copysign(np.linalg.norm(x, axis=1), x[:, 0])
                v = vectors[:, col, col:]
                v[:] = x
                v[:, 0] -= beta
                active = np.any(x[:, 1:] != 0, axis=1)
                v[~active] = 0
                v[active] /= v[active, :1]
                block = work[:, col:, col:]
                gain = 2 / (v * v).sum(1).clip(min=1.0)
                block -= v[:, :, None] * ((v[:, None, :] @ block) * gain[:, None, None])
            vectors = vectors.astype(np.float16).astype(np.float64)
            self.frame = np.broadcast_to(np.eye(frame.shape[-1]), frame.shape).copy()
            for col in range(core):
                row = vectors[:, col, :, None]
                norm = np.maximum(row.swapaxes(1, 2) @ row, 1.0e-20)
                self.frame -= 2 * row @ (row.swapaxes(1, 2) @ self.frame) / norm
        self.metric = metric.astype(np.float64)
        h, d = self.frame.shape[:2]
        self.h, self.d, self.c = h, d, core
        self.m = d - core
        self.budget = budget * h
        self.capacity = h * (budget - core * (d + 4) - 4) // (d + self.m + 8)
        self.floor = max(1, self.capacity // (2 * h))
        self.maximum = min(self.m, 48)
        self.transfer = transfer
        self.forecast = forecast
        self.uses_gate = forecast is not None
        implicit = np.arange(h) < self.capacity % h
        self.fixed = (
            implicit.astype(np.int32) + self.capacity // h
            if quotas is None
            else np.asarray(quotas, dtype=np.int32)
        )
        self.anchor = transfer and quotas is not None
        if (
            self.fixed.sum() != self.capacity
            or self.fixed.min() < self.floor
            or self.fixed.max() > self.maximum
        ):
            raise ValueError("infeasible replication quota")
        self.reset()

    def reset(self):
        self.core = encode(np.zeros((self.h, self.c, self.d)))
        self.x = encode(np.zeros((0, self.d)))
        self.u = encode(np.zeros((0, self.m)))
        self.count = np.zeros(self.h, dtype=np.int32)
        self.peak = self.state_bytes

    @property
    def state_bytes(self):
        return self.count.nbytes + sum(
            z.nbytes for pair in (self.core, self.x, self.u) for z in pair
        )

    def refine(self, x, u, z, direction, occupied, active):
        """Rotate the last component repeatedly, using half-angle formulas."""
        x, u, z, v = (t.copy() for t in (x, u, z, direction))
        active = active.copy()
        touched = np.zeros_like(occupied)
        diagonal = (x * x * self.metric[:, None]).sum(2)
        residual = (z * z * self.metric).sum(1)
        for i in range(self.pivots):
            rows = np.flatnonzero(active)
            if not len(rows):
                break
            a = diagonal[rows]
            b = residual[rows, None]
            cross = (x[rows] @ (z[rows] * self.metric[rows])[:, :, None])[..., 0]
            score = (a + b - np.hypot(a - b, 2 * cross)) / 2
            index = np.where(occupied[rows], score, np.inf).argmin(1)
            j = rows, index
            angle = (
                np.arctan2(
                    2 * cross[np.arange(len(rows)), index], diagonal[j] - residual[rows]
                )
                / 2
            )
            c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
            for factors, extra in ((x, z), (u, v)):
                old, new = factors[j], extra[rows]
                factors[j] = c * old + s * new
                extra[rows] = c * new - s * old
            touched[j] = True
            diagonal[j] = (x[j] ** 2 * self.metric[rows]).sum(1)
            loss = (z[rows] ** 2 * self.metric[rows]).sum(1)
            active[rows] = (loss > 0) & (self.count[rows] > 1)
            if i:
                active[rows] &= loss < 0.999999 * residual[rows]
            residual[rows] = loss
        norm = np.linalg.norm(u[touched], axis=1, keepdims=True).clip(min=1e-12)
        x[touched] *= norm
        u[touched] /= norm
        return x, u, residual, np.where(occupied, diagonal, np.inf)

    def project(self, u, tail):
        """Return coefficients and the unrepresented part of the new value.

        The original NumPy replay forms both projections simultaneously
        within each pass. The ordered variant follows the native second
        pass, which uses the latest residual for each direction.
        """
        p = (u @ tail[:, :, None])[..., 0]
        residual = tail - (p[:, None, :] @ u)[:, 0]
        if self.ordered:
            for j in range(u.shape[1]):
                axis = u[:, j]
                increment = np.einsum("ij,ij->i", axis, residual)
                p[:, j] += increment
                residual -= axis * increment[:, None]
        else:
            update = (u @ residual[:, :, None])[..., 0]
            residual -= (update[:, None, :] @ u)[:, 0]
            p += update
        return p, residual

    def step(
        self,
        q,
        k,
        v,
        decay,
        left,
        right,
        gate=None,
        *,
        capture=False,
        workspace=None,
        observe=None,
    ):
        if capture and self.pivots > 1:
            raise ValueError("one-action replay requires a single pivot")
        h, c, m, d = self.h, self.c, self.m, self.d
        r = max(int(self.count.max()), 1)
        occupied = np.arange(r) < self.count[:, None]
        # Keep one extra column for the innovation. Compact the surviving
        # rows once, without assembling a second pair of padded factors.
        if workspace is None:
            xx, uu = np.empty((h, r + 1, d)), np.empty((h, r + 1, m))
            tmp = np.empty((h, max(c, r), d))
        else:
            xx, uu, tmp = workspace
            xx, uu = xx[:, : r + 1], uu[:, : r + 1]
        xx[:, :r] = 0
        uu[:, :r] = 0
        x, u = xx[:, :r], uu[:, :r]
        x[occupied] = decode(self.x)
        u[occupied] = decode(self.u)
        vec = (self.frame @ v[:, :, None])[..., 0]
        tail = vec[:, c:]

        def apply(a, coeff):
            # Both inputs to this operation are private decoded arrays.
            projection = a @ right[:, :, None]
            a *= decay[:, None, :]
            term = tmp[:, : a.shape[1]]
            np.multiply(projection, left[:, None, :], out=term)
            a += term
            np.multiply(coeff[:, :, None], k[:, None, :], out=term)
            a += term
            return a

        core = apply(decode(self.core), vec[:, :c])
        self.core = encode(core)
        coeff, residual = self.project(u, tail)
        if observe is not None:
            observe(u, tail, coeff, residual)
        x = apply(x, coeff)
        a = (core @ q[:, :, None])[..., 0]
        b = (q[:, None, :] @ x.swapaxes(1, 2) @ u)[:, 0] + (q * k).sum(
            1, keepdims=True
        ) * residual
        read = (np.concatenate((a, b), 1)[:, None, :] @ self.frame)[:, 0]
        mag = np.linalg.norm(residual, axis=1)
        grow = (
            (mag > 1.0e-6 * np.linalg.norm(tail, axis=1))
            & (self.count < m)
            & np.any(k, axis=1)
        )
        z = mag[:, None] * k
        direction = residual / np.maximum(mag[:, None], 1.0e-30)
        count = self.count + grow.astype(np.int32)
        rows = np.arange(h)
        has_plane = grow & (self.count > 0)
        if self.pivots > 1:
            tx, tu, small, remaining = self.refine(
                x, u, z, direction, occupied, has_plane
            )
        else:
            # Compare all two-dimensional restrictions of the weighted Gramian.
            gram = np.empty((h, r, 2, 2))
            gram[:, :, 0, 0] = np.einsum("hij,hj,hij->hi", x, self.metric, x)
            gram[:, :, 1, 1] = (self.metric * z * z).sum(1, keepdims=True)
            gram[:, :, 0, 1] = gram[:, :, 1, 0] = np.einsum(
                "hij,hj->hi", x, self.metric * z
            )
            # Empty slots never offer a rotation. Only the winning
            # plane in each head needs eigenvectors.
            prices = np.full((h, r), np.inf)
            prices[occupied] = np.linalg.eigvalsh(gram[occupied])[:, 0]
            best = prices.argmin(1)
            span = (rows, best)
            vals, axes = np.linalg.eigh(gram[span])
            small = np.maximum(0, vals[:, 0])
            remaining = gram[:, :, 0, 0].copy()
            remaining[~occupied] = np.inf
            remaining[span] = np.where(has_plane, vals[:, 1], remaining[span])
            coef = axes[:, :, 1]
            tied = (gram[rows, best, 0, 1] == 0) & (
                gram[rows, best, 0, 0] == gram[rows, best, 1, 1]
            )
            coef[tied] = [1.0, 0.0]
        donate = remaining.argmin(1)
        cost = remaining[rows, donate]
        first = np.where(has_plane, small, cost)
        cold = grow & (count <= self.floor)
        first = np.where(grow & (self.count == 0), (self.metric * z * z).sum(1), first)
        first[(count <= self.floor) & ~grow] = np.inf
        second = np.where(has_plane & (self.count > self.floor), cost, np.inf)
        if capture:
            base = np.stack([first, second])
        if self.uses_gate:
            regression, gain, eps = self.forecast
            features = np.column_stack(
                [
                    (q * q).mean(1),
                    (k * k).mean(1),
                    (v * v).mean(1),
                    (1 - decay).mean(1),
                    (left * left).mean(1),
                    (gate * gate * gain).mean(1),
                    read.var(1) + eps,
                ]
            )
            prediction = (
                np.log(np.maximum(features, 1.0e-15)) * regression[:, :7]
            ).sum(1) + regression[:, 7]
            scale = np.exp(np.clip(prediction, -2, 2))
            first *= scale
            second *= scale
        if self.anchor:
            weight = (self.fixed + 0.5) / (self.count + 0.5)
            first *= weight
            second *= weight
        drop = (
            solve(count, first, second, self.capacity, self.maximum, cold)
            if self.transfer
            else np.maximum(0, count - self.fixed)
        )

        if capture:
            # Snapshot a completed decision before the new factors overwrite
            # the alternatives. The scorer only receives these snapshots.
            self.last = {
                "previous": self.count.copy(),
                "sensitivity": scale if self.uses_gate else np.ones(h),
                "count": count,
                "chosen": drop,
                "base": base,
                "x": x.copy(),
                "u": u.copy(),
                "z": z,
                "direction": direction,
                "winner": best,
                "donate": donate,
                "axis": coef,
                "grow": grow,
            }
        rotate = has_plane & (drop > 0)
        if self.pivots > 1:
            x[rotate] = tx[rotate]
            u[rotate] = tu[rotate]
        else:
            idx = rows[rotate]
            pos = best[rotate]
            coef = coef[rotate]
            direction_old = coef[:, :1] * u[idx, pos] + coef[:, 1:] * direction[idx]
            scale = np.maximum(
                1.0e-12, np.linalg.norm(direction_old, axis=1, keepdims=True)
            )
            x[idx, pos] = (coef[:, :1] * x[idx, pos] + coef[:, 1:] * z[idx]) * scale
            u[idx, pos] = direction_old / scale
        donate_now = (count - drop) < self.count
        occupied[rows[donate_now], donate[donate_now]] = False
        keep = np.column_stack((occupied, grow & (drop == 0)))
        xx[:, r], uu[:, r] = z, direction
        self.x = encode(xx[keep])
        self.u = encode(uu[keep], unit=True)
        self.count = keep.sum(1, dtype=np.int32)
        self.peak = max(self.peak, self.state_bytes)
        if self.peak > self.budget or not np.array_equal(self.count, count - drop):
            raise RuntimeError("replica state accounting error")
        return read

    def conditioned(self, *args):
        return self.affine(*args)

    def affine(self, *args):
        workspace = (
            np.empty((self.h, self.maximum + 1, self.d)),
            np.empty((self.h, self.maximum + 1, self.m)),
            np.empty((self.h, max(self.maximum, self.c), self.d)),
        )
        return np.stack(
            [
                self.step(*row, workspace=workspace)
                for row in zip(*(x.astype(np.float64) for x in args), strict=True)
            ]
        ).astype(np.float32)
