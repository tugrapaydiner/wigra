"""Conditional label risk for a complete trajectory of gated delta writes."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import roots_jacobi

from wigra import row_bytes

from .streams import CASES, build, generate, score


@lru_cache(maxsize=8)
def moments(d, noise):
    """First and second axial moments of normalize(key + noise * unit noise)."""

    def integrate(n):
        z, w = roots_jacobi(n, (d - 3) / 2, (d - 3) / 2)
        cosine = (1 + noise * z) / np.sqrt(1 + noise**2 + 2 * noise * z)
        return (w / w.sum()) @ np.stack((cosine, cosine**2), axis=1)

    result = integrate(64)
    if not np.allclose(result, integrate(32), rtol=0, atol=1e-13):
        raise ArithmeticError("query moment quadrature did not converge")
    return result


def support(case, task, phase):
    """Eligible previous addresses, before the random probe is drawn."""
    n, heads = task.active.shape
    live = [{} for _ in range(heads)]
    for t in range(n):
        start = t // phase * phase
        if t == start:
            live = [{} for _ in range(heads)]
        if case in ("random", "clustered", "reversal"):
            lo, hi = max(0, t - 3 * phase // 4), t
            if case == "reversal":
                lo = max(start, t - 8)
                if t - start >= 3 * phase // 4:
                    lo, hi = start, start + phase // 4
            yield [np.arange(lo, hi)] * heads
        else:
            eligible = []
            for h, records in enumerate(live):
                if task.active[t, h]:
                    records[task.key[t, h].tobytes()] = t
                eligible.append(
                    np.array([i for i in records.values() if i < t], dtype=int)
                )
            yield eligible


def transpose(x):
    return x.swapaxes(-1, -2)


def inner(x, y):
    return np.einsum("...ij,...ij->...", x, y)


def law(task, indices, start, k, v, noise):
    """Whiten the conditional linear regression for one block of writes."""
    n = len(indices)
    _, h, d = k.shape
    a, b = moments(d, noise)
    transverse = (1 - b) / (d - 1)
    eye = np.eye(d)
    cov = np.empty((n, h, d, d))
    cross = np.zeros_like(cov)
    target = np.zeros((n, h))
    live = np.zeros((n, h), bool)
    for j, row in enumerate(indices):
        t = start + j
        for i, ids in enumerate(row):
            # The sampled question is used only to check eligibility.
            if (len(ids) > 0) != (task.age[t, i] > 0):
                raise ValueError("invalid probe support")
            if not len(ids) or t < 16:
                cov[j, i] = eye
                continue
            if t - task.age[t, i] not in ids:
                raise ValueError("observed probe outside support")
            keys, values = k[ids, i], v[ids, i]
            live[j, i] = True
            cov[j, i] = transverse * eye + (b - transverse) * (keys.T @ keys) / len(ids)
            cross[j, i] = a * (keys.T @ values) / len(ids)
            target[j, i] = np.square(values).sum() / len(ids)

    span = slice(start, start + n)
    axis = (k[span] * live[..., None])[..., None]
    write = axis * v[span, :, None, :]
    # P projects off the current key. In a dormant head the key is zero.
    removed = axis @ transpose(axis)
    p = eye - removed
    cw = cov @ write
    intercept = target + inner(write, cw - 2 * cross)
    factor = np.linalg.cholesky(p @ cov @ p + removed)
    solution = np.linalg.solve(factor, p @ (cross - cw))
    spectrum = np.linalg.svd(solution, compute_uv=False) ** 2
    free = intercept - spectrum.sum(-1)
    if np.min(free) < -1e-9:
        raise ArithmeticError("negative regression residual")
    return live, transpose(factor) @ p, solution, spectrum, intercept


def cumulative(values):
    zero = np.zeros((*values.shape[:-1], 1))
    return np.concatenate((zero, values.cumsum(-1)), axis=-1)


def measure(case, seed, methods, budget, length, heads, width, phase, noise):
    task = generate(
        case, seed, length=length, heads=heads, width=width, phase=phase, noise=noise
    )
    inputs = task.inputs(0.985, 1)
    q, k, v, alpha, _ = (x.astype(np.float64) for x in inputs)
    k /= np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), 1.0e-15)
    choices = list(support(case, task, phase))
    cells = {name: build(name, budget, heads, width) for name in methods}
    ranks = {name: np.zeros(heads, int) for name in methods}
    outputs = {name: np.empty_like(task.value) for name in methods}
    capacity = {
        name: (obj.state_bytes - 4 * heads) // (2 * row_bytes(width, int(name[-1])))
        for name, obj in cells.items()
    }
    summary = {
        name: {
            "capacity": capacity[name],
            "free": 0.0,
            "pool": 0.0,
            "occupied": 0.0,
            "widths": 0.0,
            "policy": 0.0,
            "roundoff": 0.0,
        }
        for name in methods
    }
    for start in range(0, length, 16):
        block = choices[start : start + 16]
        live, transform, solution, spectrum, intercept = law(
            task, block, start, k, v, noise
        )
        n = len(block)
        idx = np.arange(n)
        best = cumulative(
            np.sort(spectrum[..., : min(width, 48)].reshape(n, -1))[:, ::-1]
        )
        local = cumulative(spectrum)
        base = intercept.sum(1)
        free = base - spectrum.sum((1, 2))
        span = slice(start, start + n)
        for name, obj in cells.items():
            counts = np.empty((n, heads), int)
            states = np.empty(solution.shape, dtype=np.float64)
            out = outputs[name]
            for i in range(n):
                t = start + i
                counts[i] = ranks[name]
                states[i] = obj.dense()
                y, r, _ = obj.run(*(x[t : t + 1] for x in inputs), trace=True)
                out[t] = y[0]
                ranks[name] = r[0]
            if np.any(counts.sum(1) > capacity[name]) or np.any(
                counts > min(width, 48)
            ):
                raise ArithmeticError("rank bound exceeded")
            states *= alpha[span, :, None, None]
            shaped = transform @ states
            credit = np.take_along_axis(local, counts[..., None], axis=-1)
            within = np.square(shaped - solution).sum((-1, -2))
            per_step = {
                "free": free,
                "pool": base - best[:, capacity[name]],
                "occupied": base - best[idx, counts.sum(1)],
                "widths": base - credit.sum((1, 2)),
                "policy": free + (within * live).sum(1),
            }
            if np.min(np.diff(np.stack(list(per_step.values())), axis=0)) < -1.0e-6:
                raise ArithmeticError("per-step risk bound violated")
            costs = summary[name]
            for field, values in per_step.items():
                costs[field] += float(values.sum())
            # Check that the decoded, idealized read represents the native one.
            dot = (q[span] * k[span]).sum(-1, keepdims=True)
            z = q[span] - dot * k[span]
            y = np.einsum("thd,thdv->thv", z, states) + dot * v[span]
            costs["roundoff"] = max(
                costs["roundoff"], float(np.max(abs(y - out[span])))
            )
    for name in methods:
        stats = score(task, outputs[name])
        result = summary[name]
        chain = [0] + [
            result[x] for x in ("free", "pool", "occupied", "widths", "policy")
        ]
        if min(np.diff(chain)) < -1.0e-5 or result["roundoff"] > 2.0e-5:
            raise ArithmeticError("conditional rank bound or read check failed")
        yield dict(
            seed=seed,
            case=case,
            method=name,
            budget=budget,
            probes=stats["probes"],
            hits=stats["hits"],
            observed=stats["error_sum"],
            **result,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument(
        "--methods",
        nargs="+",
        required=True,
        choices=["fixed4", "wigra4", "fixed8", "wigra8", "spectral8"],
    )
    args = p.parse_args()
    with args.out.open("x", newline="") as f:
        writer = None
        for seed in range(args.first, args.first + args.count):
            for case in CASES:
                for row in measure(
                    case, seed, args.methods, 2304, 512, 8, 64, 128, 0.2
                ):
                    if writer is None:
                        writer = csv.DictWriter(f, list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
            f.flush()
            print("seed", seed, flush=True)
