"""A finite adversarial dictionary with a sharp rank ceiling for robust recall."""

import csv
import sys

import numpy as np
from scipy.linalg import hadamard

from .costs import check, stream_products
from .robustness import EPS, planes
from .streams import build, unit

HEADS, WIDTH, BUDGET = 8, 64, 2304


def dictionary(rotated):
    """Same Gram matrix in both orientations. Each head permutes the labels."""
    basis = hadamard(WIDTH).astype(float) / 8
    a = 2 / 7
    b = np.sqrt(1 - 63 * (a / 8) ** 2) - a / 8
    keys = a * basis
    keys[:, 0] += b
    directions = basis
    if rotated:
        keys = keys @ basis.T
        directions = np.eye(WIDTH)
    labels = (13 * np.arange(WIDTH)[:, None] + 7 * np.arange(HEADS) + 5) % WIDTH
    centers = np.repeat(keys[:, None], HEADS, axis=1)
    return centers, labels, basis, directions


def linear_distances(matrix, centers, labels, words):
    """Minimum distance to a different class for each address and head."""
    n = WIDTH * HEADS
    radius, delta = planes(
        np.broadcast_to(matrix, (WIDTH, *matrix.shape)).reshape(n, WIDTH, WIDTH),
        words,
        centers.reshape(n, WIDTH),
        labels.ravel(),
    )
    return radius.reshape(labels.shape), delta.reshape(centers.shape)


def centered_map(directions, values):
    """One real-valued optimum under the pooled rank constraint."""
    matrices = []
    for h in range(HEADS):
        # Seven heads of rank 32 and one of rank 31. Center r+1 rows in each head.
        n = 33 if h < 7 else 32
        y = values[:n, h]
        matrices.append(directions[:n].T @ (y - y.mean(0)))
    return np.stack(matrices)


def bit_attack(keys, frame):
    # Every rival differs in 32 coordinates. Cross 17 sign boundaries.
    unequal = frame != np.roll(frame, -1, axis=0)
    chosen = unequal & (unequal.cumsum(axis=1) <= 17)
    return -1.25 * keys * chosen[:, None, :]


def evaluate(rotated):
    keys, labels, words, frame = dictionary(rotated)
    values = words[labels]
    ideal = centered_map(frame, values)
    radius, _ = linear_distances(ideal, keys, labels, words)
    if np.sum(radius > EPS) != 263 or np.linalg.matrix_rank(ideal).sum() != 255:
        raise ArithmeticError("centered map does not attain the rank bound")
    orientation = "positive" if rotated else "signed"
    yield orientation, "rank_oracle", labels.size, 263, None, None, None, None
    # Both full-rank constructions operate in real arithmetic outside the budget.
    dense = np.zeros_like(ideal)
    for key, value in zip(keys, values, strict=True):
        pred = np.einsum("bd,bdv->bv", key, dense)
        dense += key[:, :, None] * (value - pred)[:, None, :]
    add = np.einsum("ibd,ibv->bdv", keys, values)
    for method, matrix in (("real_delta", dense), ("real_add", add)):
        radius, _ = linear_distances(matrix, keys, labels, words)
        yield (
            orientation,
            method,
            labels.size,
            int((radius > EPS).sum()),
            None,
            None,
            None,
            None,
        )
    k, v = keys.astype("f"), values.astype("f")
    ones = np.ones(labels.shape, dtype="f")
    null = np.zeros_like(k[:1])
    off = np.zeros_like(ones[:1])

    def response(query, cell):
        result = []
        for q in query.astype("f"):
            # Rebuild exactly the same incoming state for every probe.
            cell.reset()
            cell.run(k, k, v, ones, ones)
            result.append(cell.run(q[None], null, null, ones[:1], off)[0])
        return np.asarray(result, float)

    def replay(query, cell):
        scores = response(query, cell) @ words.T
        if not np.isfinite(scores).all():
            raise ArithmeticError("nonfinite read")
        return scores.argmax(-1) == labels

    for method in ("wigra4", "fixed4", "gated4", "hebb4", "sign1", "hamming1"):
        cell = build(method, BUDGET, HEADS, WIDTH)
        products = check(
            stream_products(method, BUDGET, HEADS, WIDTH, cell.state_bytes),
            BUDGET,
            HEADS,
        )
        if cell.state_bytes > HEADS * BUDGET:
            raise ArithmeticError("persistent state exceeds budget")
        if method.endswith("4"):
            if method in ("wigra4", "fixed4"):
                cell.run(k, k, v, ones, ones)
                read = cell.dense().astype(float)
            else:
                eye = np.repeat(np.eye(WIDTH)[:, None], HEADS, axis=1)
                read = response(eye, cell).swapaxes(0, 1)
            radius, delta = linear_distances(read, keys, labels, words)
            safe = int(np.sum(radius > EPS + 1e-6))
            if method in ("wigra4", "fixed4") and safe > 263:
                raise ArithmeticError("rank ceiling exceeded")
        elif method == "hamming1" and not rotated:
            safe, delta = 0, bit_attack(keys, frame)
        else:
            # Equal-norm continuous scoring has its nearest boundary
            # midway to any rival. In the positive frame only one key remains.
            safe = HEADS if rotated else labels.size
            diff = np.roll(frame, -1, axis=0) - frame
            delta = (EPS - 1e-6) * unit(diff)[:, None, :]
        if np.linalg.norm(delta, axis=-1).max() > EPS:
            raise ArithmeticError("query outside the perturbation ball")

        clean = replay(keys, cell)
        survive = clean & replay(unit(keys + delta), cell)
        if method.endswith("1") and survive.sum() != safe:
            raise ArithmeticError("cache replay differs from the construction")
        yield (
            orientation,
            method,
            labels.size,
            safe,
            int(clean.sum()),
            int(survive.sum()),
            cell.state_bytes,
            products,
        )


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        ["frame", "method", "queries", "safe", "clean", "survived", "state", "products"]
    )
    for rotated in (False, True):
        out.writerows(evaluate(rotated))
