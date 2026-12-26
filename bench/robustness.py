"""Worst-case retrieval under bounded changes to each query before normalization."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .streams import CASES, build, generate, score, unit

EPS = 0.20


def planes(matrix, words, center, labels):
    """Compute the smallest signed distance to a competing class plane."""
    batch = np.arange(len(labels))
    code = matrix @ words.T
    diff = code[batch, :, labels][:, :, None] - code
    lengths = np.sqrt(np.einsum("bdc,bdc->bc", diff, diff))
    gaps = np.einsum("bd,bdc->bc", center, diff)
    nonzero = lengths > 0
    distances = np.divide(gaps, lengths, out=np.zeros_like(gaps), where=nonzero)
    distances[batch, labels] = np.inf
    closest = distances.argmin(-1)
    direction = unit(diff[batch, :, closest])
    radius = distances[batch, closest]
    delta = -(EPS - 1e-6) * direction
    delta[radius <= 0] = 0
    return radius, delta


def linear(task, method, center, mask, inputs):
    """Read the actual incoming factors before every write and replay the attack."""
    q, k, v, alpha, _ = inputs
    steps, heads, dim = k.shape
    state = build(method, 2304, heads, dim)
    clean = np.empty_like(q)
    radius = np.full(mask.shape, -np.inf)
    delta = np.zeros_like(center)
    words = task.vocabulary.astype(float)
    discrepancy = 0
    for i in range(0, steps, 16):
        s = slice(i, i + 16)
        matrices = []
        for j in range(i, min(i + 16, steps)):
            matrices.append(state.dense())
            clean[j] = state.run(*(a[j : j + 1] for a in inputs))[0]
        M = np.asarray(matrices, float) * alpha[s, :, None, None]
        address = k[s].astype(float)
        residual = v[s] - np.einsum("thd,thde->the", address, M)
        M += address[:, :, :, None] * residual[:, :, None]
        predicted = np.einsum("thd,thde->the", q[s], M)
        discrepancy = max(discrepancy, float(np.max(np.abs(predicted - clean[s]))))
        valid = mask[s]
        if valid.any():
            radius[s][valid], delta[s][valid] = planes(
                M[valid], words, center[s][valid], task.answer[s][valid]
            )
    if discrepancy > 2.0e-5:
        raise ArithmeticError("decoded linear read mismatch")
    return certificates(radius), delta, clean, discrepancy


def certificates(radius):
    if np.isnan(radius).any():
        raise ArithmeticError("invalid boundary")
    return radius > 0.100001, radius > EPS + 1.0e-6


def packed(x):
    bits = np.packbits(x < 0, axis=-1, bitorder="little")
    return bits.view("<u8")[..., 0]


def histories(task, mask, center):
    """Reconstruct sign cache candidates in order, including the current write."""
    capacity = (2304 - 4) // 16
    keys = packed(task.key)
    pos = packed(center[mask])
    words = task.vocabulary
    labels = {v.tobytes(): i for i, v in enumerate(words)}
    tables = [{} for _ in range(mask.shape[1])]
    n = len(pos)
    codes = np.zeros((n, capacity + 1), np.uint64)
    values = np.full(codes.shape, -1, int)
    current = np.zeros(codes.shape, bool)
    match = np.empty(n, int)
    index = 0
    for t in range(len(keys)):
        for h, table in enumerate(tables):
            write = task.active[t, h]
            if write:
                address = keys[t, h]
                table.pop(address, None)
                label = labels[task.value[t, h].tobytes()]
                table[address] = label
            if mask[t, h]:
                k = len(table)
                candidates = list(table)
                values[index, :k] = list(table.values())
                codes[index, :k] = candidates
                match[index] = candidates.index(pos[index])
                current[index, k - 1] = write
                index += 1
            if len(table) > capacity:
                table.pop(next(iter(table)))
    return codes, values, current, match


def challenges(x, unequal, wrong, positive):
    """Find the cheapest set of bit flips to outrank the matching address."""
    # An older entry must be strictly closer. A newer one wins ties.
    idx, j = np.nonzero(wrong)
    count = np.bitwise_count(unequal[idx, j]).astype(int)
    need = (count + (j > positive[idx])) // 2 + (j < positive[idx])
    order = np.argsort(np.abs(x), axis=1, stable=True)
    bits = np.uint64(1) << order.astype(np.uint64)
    eligible = (bits[idx] & unequal[idx, j, None]) != 0
    flips = eligible & (eligible.cumsum(-1, dtype=np.uint8) <= need[:, None])
    prices = np.take_along_axis(x * x, order, axis=1)
    cost = np.einsum("ij,ij->i", prices[idx], flips)
    # A competing address can require more changes than the accessible bits.
    cost[flips.sum(1) < need] = np.inf
    best = np.full(len(x), np.inf)
    np.minimum.at(best, idx, cost)
    chosen = np.flatnonzero((cost == best[idx]) & (cost < EPS**2))
    use, selection = np.unique(idx[chosen], return_index=True)
    changes = np.zeros_like(x, bool)
    changes[use[:, None], order[use]] = flips[chosen[selection]]
    change = np.where(changes, np.where(x < 0, 1.0e-8, -1.0e-8) - x, 0.0)
    change[np.linalg.norm(change, axis=-1) > EPS] = 0
    # If the matching address decodes to the wrong class, the center suffices.
    missing = wrong[np.arange(len(x)), positive]
    best[missing], change[missing] = 0, 0
    return np.sqrt(best), change


def hamming(task, method, center, mask, inputs):
    codes, values, current, positive = histories(task, mask, center)
    x = center[mask]
    unequal = codes ^ packed(x)[:, None]
    decoded = (np.where(task.vocabulary < 0, -1.0, 1.0) @ task.vocabulary.T).argmax(1)
    classes = np.where(current, values, decoded[values])
    wrong = (values >= 0) & (classes != task.answer[mask][:, None])
    r = np.empty(len(x))
    perturbation = np.empty_like(x)
    for i in range(0, len(x), 128):
        s = slice(i, i + 128)
        r[s], perturbation[s] = challenges(x[s], unequal[s], wrong[s], positive[s])
    delta = np.zeros_like(center)
    radius = np.full(mask.shape, -np.inf)
    delta[mask], radius[mask] = perturbation, r
    clean = build(method, 2304, 8, 64).run(*inputs)
    return certificates(radius), delta, clean, 0.0


def cap_maximum(parallel, perpendicular, eps):
    # Maximize one logit difference on a spherical cap.
    c = np.sqrt(1 - eps**2)
    length = np.hypot(parallel, perpendicular)
    return np.where(parallel >= c * length, length, c * parallel + eps * perpendicular)


def continuous(task, method, center, mask, inputs):
    """Bound sign-key softmax scores relative to the matching address."""
    codes, values, current, match = histories(task, mask, center)
    words = task.vocabulary.astype(float)
    level = float(np.float32(0.797885) / 8)
    # First half for sign-coded rows, second half for the unrounded current row.
    candidates = np.vstack((np.where(words < 0.0, -level, level), words))
    scores = candidates @ words.T
    ids = values + current * len(words)
    rows = np.arange(len(ids))
    target = task.answer[mask]
    pos = ids[rows, match]
    competing = scores[pos].copy()
    competing[rows, target] = -np.inf
    lead = scores[pos, target] - competing.max(1)
    penalty = scores.max(1)[ids] - scores[ids, target[:, None]]
    penalty[values < 0] = 0
    penalty[rows, match] = 0
    live = unit(task.key[mask].astype(float))
    x = center[mask]
    query = task.query[mask].astype(float)
    actual = build(method, 2304, 8, 64).run(*inputs)
    response = actual[mask]
    perturb = np.zeros_like(x)
    safe = np.zeros((2, len(x)), bool)
    error = 0
    for i in range(0, len(x), 128):
        s = slice(i, i + 128)
        b = np.arange(len(rows[s]))
        features = np.where(
            (codes[s, :, None] >> np.arange(64, dtype=np.uint64)) & 1, -0.125, 0.125
        )
        features = np.where(current[s, :, None], live[s, None], features)
        # Check projection, packing, and cache order against the native read.
        logits = 24 * np.einsum("bkd,bd->bk", features, query[s])
        logits[values[s] < 0] = -np.inf
        weights = np.exp(logits - logits.max(1, keepdims=True))
        weights /= weights.sum(1, keepdims=True)
        predicted = np.einsum("bk,bkd->bd", weights, candidates[ids[s]])
        error = max(error, float(np.max(abs(predicted - response[s]))))
        diff = features - features[b, match[s]][:, None, :]
        parallel = np.einsum("bkd,bd->bk", diff, x[s])
        tangent = diff - parallel[:, :, None] * x[s, None]
        perp = np.linalg.norm(tangent, axis=-1)
        for j, eps in enumerate((0.1, EPS)):
            maximum = cap_maximum(parallel, perp, eps)
            cost = penalty[s] * np.exp(24 * maximum)
            safe[j, s] = lead[s] > cost.sum(-1) + 1.0e-6
        # Try the direction most favoring the largest possible adverse term.
        k = cost.argmax(1)
        r = EPS - 1.0e-6
        proposal = -r * r * x[s] + r * np.sqrt(1 - r * r) * unit(tangent[b, k])
        perturb[s] = np.where(
            (
                parallel[b, k]
                >= np.sqrt(1 - r * r) * np.hypot(parallel[b, k], perp[b, k])
            )[:, None],
            0.0,
            proposal,
        )
    if error > 2.0e-5:
        raise ArithmeticError("sign cache replay mismatch")
    delta = np.zeros_like(center)
    delta[mask] = perturb
    tests = np.zeros((2, *mask.shape), bool)
    tests[:, mask] = safe
    return tests, delta, actual, error


def measure(case, seed, methods):
    task = generate(case, seed)
    inputs = task.inputs(0.985, 1)
    mask = task.age > 0
    mask[:16] = False
    t, h = np.indices(mask.shape)
    center = unit(task.key[t - task.age, h].astype(float))
    for name in methods:
        evaluate = {"hamming1": hamming, "sign1": continuous}.get(name, linear)
        (safe_10, safe_20), delta, clean, discrepancy = evaluate(
            task, name, center, mask, inputs
        )
        largest = float(np.max(np.linalg.norm(delta, axis=-1)))
        if not 0 <= largest <= EPS:
            raise ArithmeticError("invalid query perturbation")

        # The address choice and the gold label are available only to the scorer.
        def replay(x, method=name):
            query = np.where(mask[:, :, None], unit(x), task.query).astype("f")
            response = build(method, 2304, 8, 64).run(query, *inputs[1:])
            return (response[mask] @ task.vocabulary.T).argmax(-1) == task.answer[mask]

        at_center = replay(center)
        attacked = replay(center + delta)
        certified = safe_20[mask]
        if np.any(certified & ~(attacked & at_center)):
            raise ArithmeticError("unexpected boundary crossing")
        yield {
            "seed": seed,
            "case": case,
            "method": name,
            "probes": int(mask.sum()),
            "hits": score(task, clean)["hits"],
            "center": int(at_center.sum()),
            "safe_10": int(safe_10[mask].sum()),
            "safe_20": int(certified.sum()),
            "survived": int((at_center & attacked).sum()),
            "max_change": largest,
            "roundoff": discrepancy,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--methods", nargs="+", required=True)
    args = p.parse_args()
    with args.out.open("x", newline="") as f:
        writer = None
        for seed in range(args.first, args.first + args.count):
            for case in CASES:
                for row in measure(case, seed, args.methods):
                    if writer is None:
                        writer = csv.DictWriter(f, list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
            print("seed", seed, flush=True)
