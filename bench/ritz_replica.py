"""NumPy replication of the centered two-direction recurrence.

The verification path uses dense transforms, double precision, direct
inversion and a QR decomposition of each pair of candidate directions.
It shares no native allocator or solver code with the measured path.
"""

import numpy as np

from bench.replica import decode, encode, solve


def _frame(basis, core):
    """Recover the packed reflectors by reflecting successive columns."""
    h, d, _ = basis.shape
    columns = basis[:, :core].transpose(0, 2, 1).astype(np.float64)
    result = np.broadcast_to(np.eye(d), (h, d, d)).copy()
    for j in range(core):
        block = columns[:, j:, j:]
        u = block[:, :, 0].copy()
        u[:, 0] += np.copysign(np.linalg.norm(u, axis=1), u[:, 0])
        active = (u[:, 1:] != 0).any(1)
        u[~active] = 0
        u[active] /= u[active, :1]
        reflect(block, u)
        reflect(result[:, j:, :], u.astype(np.float16).astype(np.float64))
    return result


def reflect(x, u):
    beta = 2 / (u * u).sum(1).clip(min=1.0e-25)
    x -= u[:, :, None] * ((u[:, None, :] @ x) * beta[:, None, None])


def rays(x, metric, count):
    """Batched inverse and Rayleigh-Ritz reduction on zero-padded columns."""
    h, n, _ = x.shape
    ids = np.arange(h)
    last = count - 1
    gram = (x * metric[:, None]) @ x.transpose(0, 2, 1)
    diag = np.diagonal(gram, axis1=1, axis2=2)
    scale = (diag.sum(1) - diag[ids, last]) / last
    ridge = 1.0e-4 * np.maximum(1.0, scale)
    b = np.linalg.inv(gram + np.eye(n) * ridge[:, None, None])
    residents = np.arange(n) < last[:, None]
    peak = np.where(residents, np.diagonal(b, axis1=1, axis2=2), -np.inf).argmax(1)
    columns = np.stack((b[ids, last], b[ids, peak]), -1)
    q = np.linalg.qr(columns, mode="reduced")[0]
    costs, mix = np.linalg.eigh(q.transpose(0, 2, 1) @ gram @ q)
    return costs.clip(min=0), q @ mix


def _cut(x, u, v, count, next_vector=None):
    last = np.arange(len(count)), count - 1
    normal = v.copy()
    normal[last] += np.copysign(1.0, v[last])
    reflect(x, normal)
    reflect(u, normal)
    if next_vector is not None:
        reflect(next_vector[:, :, None], normal)
        next_vector[last] = 0


def _relative(values):
    log = np.log(np.maximum(values, 1.0e-35))
    return np.exp((log - np.median(log)).clip(-4.5, 4.5))


class Replica:
    """One independent INT8 stream; the padded arrays live for one step."""

    def __init__(self, fit, layer, policy="calibrated"):
        if policy not in (
            "calibrated",
            "energy",
            "fixed",
            "raw",
            "isotropic",
            "equal",
            "rebase",
        ):
            raise ValueError("unknown verification policy")
        self.policy = policy
        self.core = int(fit["core"])
        self.key = fit["key"][layer].astype(np.float64)
        self.h, self.d = self.key.shape
        self.w = self.d - 1 - self.core
        self.quota = fit["quotas"][layer].astype(np.int32)
        self.budget = 2304 * self.h
        self.slots = (self.budget - self.h * (4 + 68 * self.core)) // (
            self.d + self.w + 8
        )
        self.floor = max(self.slots // (2 * self.h), 1)
        if policy == "equal":
            base, left = divmod(self.slots, self.h)
            self.quota = np.full(self.h, base, dtype=np.int32) + (
                np.arange(self.h) < left
            )
        if self.quota.sum() != self.slots or not np.all(
            (self.quota >= self.floor) & (self.quota <= self.w)
        ):
            raise ValueError("infeasible quotas")
        metric = (
            1.0 if policy == "isotropic" else fit["metric"][layer].astype(np.float64)
        )
        self.metric = metric / self.key**2
        self.weights = np.sqrt(
            _relative(fit["slope"][layer]) / _relative(fit["price"][layer])
        )
        if policy == "raw":
            self.weights.fill(1.0)
        gain = fit["value"][layer].astype(np.float64)
        h, d = gain.shape
        normal = gain.copy()
        normal[:, -1] += np.linalg.norm(gain, axis=1)
        full = np.broadcast_to(np.eye(d), (h, d, d)).copy()
        reflect(full, normal)
        matrix = _frame(fit["basis"][layer], self.core) @ full[:, :-1]
        self.analysis = matrix * gain[:, None, :]
        self.synthesis = matrix / gain[:, None, :]
        self.reset()

    @property
    def state_bytes(self):
        return self.count.nbytes + sum(
            a.nbytes for packet in (self.core_state, self.x, self.u) for a in packet
        )

    def reset(self):
        self.count = np.zeros(self.h, dtype=np.int32)
        self.core_state = encode(np.zeros((self.h, self.core, self.d)))
        self.x = encode(np.zeros((0, self.d)))
        self.u = encode(np.zeros((0, self.w)))
        self.peak = self.state_bytes

    def _project(self, x, u, count, grow, write):
        c = self.count
        fixed = self.policy in ("fixed", "equal", "rebase")
        need = count > self.quota if fixed else count > self.floor
        i = np.flatnonzero(need)
        if not len(i):
            return count
        roots = np.zeros((*x.shape[:2], 2))
        costs = np.full((self.h, 2), np.inf)
        if self.policy == "rebase":
            for j in i:
                k = count[j] - 1
                a = x[j, :k] * np.sqrt(self.metric[j])
                b = x[j, k] * np.sqrt(self.metric[j])
                penalty = 0.0001 * max(1.0, (a * a).sum() / k)
                system = np.vstack((a.T, np.sqrt(penalty) * np.eye(k)))
                s = np.linalg.lstsq(system, np.r_[b, np.zeros(k)], rcond=None)[0]
                roots[j, : k + 1, 0] = np.r_[-s, 1.0] / np.sqrt(1 + s @ s)
        else:
            costs[i], roots[i] = rays(x[i], self.metric[i], count[i])
        if fixed:
            drop = np.maximum(count - self.quota, 0)
        else:
            if self.policy == "energy":
                costs[need & grow, 0] = write[need & grow]
                costs[:, 1] = np.maximum(costs[:, 1], costs[:, 0])
            costs[~(grow & (c > self.floor)), 1] = np.inf
            costs *= (self.weights * ((self.quota + 0.5) / (c + 0.5)) ** 3)[:, None]
            drop = solve(
                np.maximum(count, self.floor),
                costs[:, 0],
                costs[:, 1],
                self.slots,
                self.w,
            )
        for j in range(2):
            mask = drop > j
            if not mask.any():
                continue
            a, b = x[mask], u[mask]
            next_vector = roots[mask, :, 1] if j == 0 and drop.max() == 2 else None
            _cut(a, b, roots[mask, :, j], count[mask] - j, next_vector)
            if next_vector is not None:
                roots[mask, :, 1] = next_vector
            x[mask], u[mask] = a, b
        return count - drop

    def step(self, q, k, v, decay, left, right):
        q, k = q / self.key, k * self.key
        left, right = left * self.key, right / self.key
        values = (self.analysis @ v[:, :, None])[..., 0]
        tail = values[:, self.core :]
        n = max(2, int(self.count.max()) + 1)
        x = np.zeros((self.h, n, self.d))
        u = np.zeros((self.h, n, self.w))
        active = np.arange(n) < self.count[:, None]
        x[active], u[active] = decode(self.x), decode(self.u)
        p = (u @ tail[:, :, None])[..., 0]
        residual = tail - (p[:, None] @ u)[:, 0]
        for j in range(n - 1):
            delta = np.einsum("ij,ij->i", u[:, j], residual)
            p[:, j] += delta
            residual -= u[:, j] * delta[:, None]

        def advance(previous, amount):
            old = previous @ right[:, :, None]
            return (
                previous * decay[:, None]
                + old * left[:, None]
                + amount[:, :, None] * k[:, None]
            )

        core = advance(decode(self.core_state), values[:, : self.core])
        self.core_state = encode(core)
        x = advance(x, p)
        a = (core @ q[:, :, None])[..., 0]
        b = (q[:, None] @ x.transpose(0, 2, 1) @ u)[:, 0] + np.sum(
            k * q, 1, keepdims=True
        ) * residual
        read = (np.concatenate((a, b), axis=1)[:, None] @ self.synthesis)[:, 0]
        size = np.linalg.norm(residual, axis=1)
        grow = (
            (size > 1.0e-6 * np.linalg.norm(tail, axis=1))
            & (self.count < self.w)
            & np.any(k, axis=1)
        )
        positions = grow, self.count[grow]
        x[positions] = size[grow, None] * k[grow]
        u[positions] = residual[grow] / size[grow, None]
        count = self.count + grow.astype(np.int32)
        write = (np.sum(p * p, 1) + size**2) * np.sum(k * k, 1)
        self.count = self._project(x, u, count, grow, write)
        keep = np.arange(n) < self.count[:, None]
        self.x, self.u = encode(x[keep]), encode(u[keep], unit=True)
        self.peak = max(self.peak, self.state_bytes)
        if (
            self.peak > self.budget
            or np.maximum(self.count, self.floor).sum() > self.slots
        ):
            raise RuntimeError("reserved pool exceeded")
        return read

    def affine(self, *args):
        streams = (x.astype(np.float64) for x in args)
        return np.array(
            [self.step(*row) for row in zip(*streams, strict=True)], dtype=np.float32
        )
