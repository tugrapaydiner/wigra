"""Replicate INT4 rank allocation and two sign caches on separate streams."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import streams

METHODS = ("wigra4", "fixed4", "hamming1", "sign1")
H, D, FLOOR, CAP, BUDGET = 8, 64, 15, 48, 2304
SLOTS = H * (BUDGET - 4) // (D + 8)
PAIRS = (BUDGET - 4) // 16


def compress(rows, unit):
    largest = np.abs(rows).max(1)
    inv = np.divide(7.0, largest, where=largest > 7e-30, out=np.zeros_like(largest))
    z = np.rint(rows * inv[:, None])
    denom = np.square(z).sum(1).clip(min=1)
    scale = 1 / np.sqrt(denom) if unit else (z * rows).sum(1) / denom
    codes = (z + 7).astype(np.uint8)
    return (codes[:, ::2] | (codes[:, 1::2] << 4)), scale.astype(np.float32)


def decode(bits, scale):
    values = np.stack([bits & 15, bits >> 4], axis=-1).reshape(len(scale), D)
    return (values.astype(np.float64) - 7) * scale[:, None]


def allocate(count, added, loss1, loss2):
    """Dynamic program ordered by deferred requests, cost and then head."""
    expanded = count + added
    low = np.maximum(0, expanded - CAP)
    high = added.astype(int) + (count > FLOOR)
    need = int(max(low.sum(), expanded.sum() - SLOTS))
    if need == low.sum():
        return low
    # A base-three number encodes removals. On an exact tie prefer earlier heads.
    states = {0: (0, 0.0, 0)}
    for a, b, cold, x, y in zip(
        low.tolist(),
        high.tolist(),
        (expanded <= FLOOR).tolist(),
        loss1.tolist(),
        loss2.tolist(),
        strict=True,
    ):
        layer = {}
        costs = (0.0, x, x + y)
        for n, (missed, loss, path) in states.items():
            for k in range(a, min(need - n, b) + 1):
                score = (missed + cold * k, loss + costs[k], 3 * path - k)
                if n + k not in layer or score < layer[n + k]:
                    layer[n + k] = score
        states = layer
    code = -states[need][2]
    return np.array([code // (3**j) % 3 for j in reversed(range(len(count)))])


def packed(values, fixed):
    """Use an implicit triangular correction and batched eigensolvers in FP64."""
    h = np.arange(H)
    quota = SLOTS // H + (h < SLOTS % H)
    count = np.zeros(H, np.int32)
    key = np.empty((SLOTS, D // 2), np.uint8)
    val = np.empty_like(key)
    scale = np.empty((2, SLOTS), np.float32)
    payload = sum(a.nbytes for a in (key, val, scale, count))
    outputs = []
    trace = []
    for q, k, v, alpha, beta in zip(
        *(x.astype(np.float64) for x in values), strict=True
    ):
        width = max(int(count.max()), 1)
        valid = np.arange(width) < count[:, None]
        size = int(count.sum())
        x = np.zeros((H, width, D))
        u = np.zeros_like(x)
        x[valid] = decode(key[:size], scale[0, :size])
        u[valid] = decode(val[:size], scale[1, :size])
        # Compute the pre-reduction read directly in the incoming frame.
        coeff = beta * (q * k).sum(1)
        back = alpha[:, None] * (q - coeff[:, None] * k)
        out = (back[:, None, :] @ x.transpose(0, 2, 1) @ u)[:, 0] + coeff[:, None] * v
        outputs.append(out)
        # A second sequential projection is equivalent to solving
        # (I + strict_lower(U U^T)) c = U w for its correction c.
        trans = u.transpose(0, 2, 1)
        p = u @ v[:, :, None]
        w = v[:, :, None] - trans @ p
        correction = np.linalg.solve(np.eye(width) + np.tril(u @ trans, -1), u @ w)
        w = (w - trans @ correction)[:, :, 0]
        x *= alpha[:, None, None]
        x += beta[:, None, None] * (p + correction - x @ k[:, :, None]) * k[:, None, :]
        mag = np.linalg.norm(w, axis=1)
        added = (
            (beta > 0) & (mag > 1.0e-6 * np.linalg.norm(v, axis=1)) & np.any(k, axis=1)
        )
        axis = w / mag.clip(min=1.0e-30)[:, None]
        z = k * (mag * beta)[:, None]
        # Solve all incumbent-innovation planes at once.
        gram = np.empty((H, width, 2, 2))
        gram[:, :, 0, 0] = (x * x).sum(2)
        gram[:, :, 1, 1] = (z * z).sum(1)[:, None]
        gram[:, :, 0, 1] = gram[:, :, 1, 0] = (x @ z[:, :, None])[:, :, 0]
        energies, vectors = np.linalg.eigh(gram)
        small = np.where(valid, energies[:, :, 0].clip(min=0), np.inf)
        pivot = small.argmin(1)
        pair = h, pivot
        rotate = added & (count > 0)
        prices = np.where(valid, gram[:, :, 0, 0], np.inf)
        prices[pair] = np.where(rotate, energies[:, :, 1][pair], prices[pair])
        donor = prices.argmin(1)
        extra = prices[h, donor]
        first = np.where(added, np.where(rotate, small[pair], gram[:, 0, 1, 1]), extra)
        expanded = count + added
        if fixed:
            drop = np.maximum(expanded - quota, 0)
        else:
            drop = allocate(count, added, first, np.maximum(first, extra))
        change = rotate & (drop > 0)
        chosen = (h[change], pivot[change])
        plane = vectors[chosen][:, :, 1]
        # Keep the incumbent if either eigenvector is optimal.
        ties = energies[chosen][:, 0] == energies[chosen][:, 1]
        plane[ties] = (1.0, 0.0)
        c, s = plane.T[:, :, None]
        new = c * u[chosen] + s * axis[change]
        norm = np.linalg.norm(new, axis=1, keepdims=True)
        norm[norm <= 1e-12] = 1
        u[chosen] = new / norm
        x[chosen] = norm * (c * x[chosen] + s * z[change])
        after = expanded - drop
        if (
            after.sum() > SLOTS
            or (after > CAP).any()
            or (after < np.minimum(count, FLOOR)).any()
        ):
            raise ArithmeticError("invalid replica allocation")
        present = after < count
        valid[h[present], donor[present]] = False
        mask = np.column_stack([valid, after > count])
        packed_x = np.concatenate([x, z[:, None, :]], axis=1)[mask]
        packed_u = np.concatenate([u, axis[:, None, :]], axis=1)[mask]
        size = len(packed_x)
        count[:] = after
        key[:size], scale[0, :size] = compress(packed_x, False)
        val[:size], scale[1, :size] = compress(packed_u, True)
        trace.append(count.copy())
    return np.array(outputs), np.array(trace), payload


def signs(values):
    """Newest-first cache. Both read rules have identical positions and evictions."""
    q, k, v, _, beta = values
    table = np.zeros((H, PAIRS, 2, 8), np.uint8)
    count = np.zeros(H, np.int32)
    rows = np.arange(H)
    positions = np.arange(PAIRS)
    matches = []
    averages = []
    trace = []
    for t in range(len(q)):
        entry = np.packbits(np.stack([k[t], v[t]], axis=1) < 0, axis=-1)
        write = beta[t] > 0
        used = positions < count[:, None]
        same = (
            (entry[:, None, 0, :] == table[:, :, 0, :]).all(-1) & write[:, None] & used
        )
        old = used & ~same
        bits = np.unpackbits(table, axis=-1)
        keys = 1.0 - 2.0 * bits[:, :, 0, :]
        answers = (1.0 - 2.0 * bits[:, :, 1, :]) * (0.797885 / 8.0)
        # Maximize agreement in sign space, preferring the latest entry.
        query = np.where(q[t] < 0, -1.0, 1.0)
        affinity = (keys @ query[:, :, None])[:, :, 0]
        affinity[~old] = -np.inf
        current = ((1.0 - 2.0 * np.unpackbits(entry[:, 0, :], axis=-1)) * query).sum(1)
        choice = answers[rows, affinity.argmax(1)]
        choice[~old.any(1)] = 0
        fresh = write & (current >= affinity.max(1))
        choice[fresh] = v[t, fresh]
        matches.append(choice)
        # The current write participates as a full-precision pair.
        logits = (keys @ q[t, :, :, None])[:, :, 0] / 8.0
        logits[~old] = -np.inf
        new = (q[t].astype(float) * k[t]).sum(1) / np.linalg.norm(
            k[t].astype(float), axis=1
        ).clip(min=1.0e-12)
        scores = np.column_stack([logits, np.where(write, new, -np.inf)])
        weights = np.exp(24 * (scores - scores.max(1, keepdims=True).clip(min=-1)))
        weights /= weights.sum(1, keepdims=True).clip(min=1e-24)
        averages.append(
            (weights[:, None, :-1] @ answers)[:, 0] + weights[:, -1:] * v[t]
        )
        for i in np.flatnonzero(write):
            keep = table[i, old[i]][: PAIRS - 1]
            table[i, 0] = entry[i]
            table[i, 1 : 1 + len(keep)] = keep
            count[i] = 1 + len(keep)
        trace.append(count.copy())
    return (
        (np.array(matches), np.array(averages)),
        np.array(trace),
        table.nbytes + count.nbytes,
    )


def compare(trial, values, method, alternate):
    cell = streams.build(method, BUDGET, H, D)
    expected, widths, _ = cell.run(*values, trace=True)
    actual, counts, state = alternate
    if state != cell.state_bytes or state > H * BUDGET or not np.isfinite(actual).all():
        raise ArithmeticError("different payload or nonfinite output")
    selected = trial.age > 0
    selected[:16] = False
    ref = (expected[selected] @ trial.vocabulary.T).argmax(1)
    other = (actual[selected] @ trial.vocabulary.T).argmax(1)
    target = trial.answer[selected]
    hits = int((ref == target).sum())
    if hits != streams.score(trial, expected)["hits"]:
        raise ArithmeticError("native score mismatch")
    return {
        "method": method,
        "state": state,
        "probes": len(other),
        "hits": hits,
        "alternate_hits": int((other == target).sum()),
        "same_label": int((ref == other).sum()),
        "rank_entries": counts.size,
        "rank_matches": int((counts == widths).sum()),
        "squared_difference": float(
            np.square(actual[selected] - expected[selected]).sum()
        ),
    }


def evaluate(path, first, count, methods=METHODS):
    if (
        not 0 < len(methods) == len(set(methods))
        or not set(methods) <= set(METHODS)
        or count < 1
    ):
        raise ValueError("invalid replication settings")
    with path.open("x", newline="") as out:
        table = None
        for seed in range(first, first + count):
            for case in streams.CASES:
                trial = streams.generate(case, seed)
                values = trial.inputs(0.985, 1.0)
                (near, average), trace, size = signs(values)
                for method in methods:
                    if method in ("wigra4", "fixed4"):
                        output = packed(values, method == "fixed4")
                    else:
                        output = near if method == "hamming1" else average, trace, size
                    row = {
                        "seed": seed,
                        "case": case,
                        **compare(trial, values, method, output),
                    }
                    if table is None:
                        table = csv.DictWriter(
                            out, fieldnames=list(row), lineterminator="\n"
                        )
                        table.writeheader()
                    table.writerow(row)
                out.flush()
            print("seed", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    args = parser.parse_args()
    evaluate(args.out, args.first, args.count, args.methods)
