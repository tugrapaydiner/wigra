"""Predefined update budgets and method-specific analytical checks."""

import re

from wigra import row_bytes
from wigra.budget import (
    core_products,
    matching_products,
    packet_products,
    plane_products,
)

# Scalar product or division allowances per head, pooled over a layer.
LIMITS = {1152: 32768, 2304: 65536, 4352: 131072}


def matrix_products(h, d, e):
    return h * (10 * d * e + 20 * (d + e))


def periodic_products(h, d, e, period):
    return h * ((4 * period + 5) * d * e + 10 * (d + e))


def stream_products(name, budget, heads, width, state):
    if name == "dense" or name.startswith(("spectral", "rebase")):
        return None
    mode, bits = re.fullmatch(r"([a-z]+)([0-9]+)", name).groups()
    d, b = width, int(bits)
    if mode in ("gated", "ia", "delta", "hebb"):
        used = state // heads
        active = max(
            i
            for i in range(1, d + 1)
            if d * row_bytes(i, b) + 4 * i * (mode == "ia") <= used
        )
        return matrix_products(heads, active, d)
    if mode == "pace":
        return periodic_products(heads, d, d, 1)
    if mode in ("fifo", "map", "pool", "heavy", "sign", "hamming", "sink", "tova"):
        scale = 0 if mode in ("sign", "hamming") or b >= 16 else 4
        pair = 2 * ((d * b + 7) // 8 + scale) + 4 * (mode in ("heavy", "pool"))
        slots = (state - 4 * heads) // pair
        # A Hamming search uses one population count per slot. Charge the
        # same arithmetic ceiling as for scalar attention for comparability.
        return slots * (6 * d + 16) + heads * (12 * d + 48)
    total = (state - 4 * heads) // (2 * row_bytes(d, b))
    if mode in ("matching", "star", "local"):
        return matching_products(heads, d, d, total)
    cost = packet_products if mode == "packet" else plane_products
    return cost(heads, d, d, total)


def refinement(name):
    """An optional xN suffix specifies N sequential planes per innovation."""
    match = re.fullmatch(
        r"((?:branch|adaptive|causal|weighted)[0-9]+)x([2-9]|1[0-6])", name
    )
    return (match[1], int(match[2])) if match else (name, 1)


def recurrent_products(name, budget, compact):
    name, pivots = refinement(name)
    h = 32
    d = 64
    if name in ("dense", "spectral", "rebase", "rebase_tuned"):
        return None
    if name in ("step4", "dual4"):
        # Two products to unpack, five to update and read, seven to
        # normalize, fit column scales once and requantize.
        return h * (14 * d * d + 32 * d)
    if name in ("int4", "int8"):
        return matrix_products(h, d, d)
    if name in ("pace", "pace64", "aligned8"):
        b = 8 if name == "aligned8" else 4
        group = 64 if name == "pace64" else 32
        used = d * (d * b // 8 + 2 * d // group)
        period = 1 + max(0, (h * (budget - used) - 4) // (h * d * 10))
        return periodic_products(h, d, d, period)
    match = re.fullmatch(
        r"(shared|head|weighted|branch|hybrid|adaptive|predict|causal|packet)([0-9]+)",
        name,
    )
    c = (
        int(match[2])
        if match
        else (min(d, budget // row_bytes(d, 8)) if name == "core" else 0)
    )
    base = (
        core_products(
            h,
            d,
            d,
            c,
            compact=compact,
            conditioned=name.startswith(("causal", "predict", "packet")),
        )
        if c
        else 0
    )
    if name == "core":
        return base
    total = (
        h
        * (budget - 4 - c * row_bytes(d, 8))
        // (row_bytes(d, 8) + row_bytes(d - c, 8))
    )
    total = min(total, h * min(48, d - c))
    if name.startswith("packet"):
        return base + packet_products(h, d, d - c, total)
    return base + plane_products(h, d, d - c, total, pivots)


def check(products, budget, heads):
    if budget in LIMITS and products is not None and products > heads * LIMITS[budget]:
        raise ValueError("method exceeds the arithmetic allowance")
    return products


def bolt_products(method, length, observed, batch, steps, transformed, direct):
    """Conservative GEMM/attention multiply counts for global Bolt caches.

    Excludes common model layers, SVD, vector operations and scalar codecs.
    Charges reconstruction once per source, attention once per consumer.
    """
    d, heads = 512, 56
    n = length
    probes = heads * observed
    full = 6 * n * d * d
    encode = decode = 0
    if transformed or method.startswith("turbo") or method == "cobra":
        encode = decode = full
    if transformed:
        # Bound all direction methods by the most expensive live metric.
        encode += probes * (4 * n * d + d * d + d)
        if method in ("shapeguard", "shaperate", "flatguard", "shapequota"):
            # Project sensitivities at every token before summing directions.
            encode += probes * n * d
    elif method in ("snap", "attention", "rdkv"):
        encode = 4 * probes * n * d
    elif method in ("wigra", "fixed", "mixed", "mass", "energy"):
        encode = 6 * probes * n * d
    elif method in ("page", "numpyguard", "numpyquota", "numpyrate"):
        # SVD and explicit Sylvester matrix products are quality references.
        return None, None
    common = 2 * heads * batch * steps * d
    if direct:
        decode = common * (n + steps + d + 6)
    else:
        decode += common * (n + steps)
    if (
        observed == 16
        and n >= 1024
        and (encode > 16 * n * d * d or decode > full + common * (n + steps + d + 6))
    ):
        raise ValueError("cache matrix product budget exceeded")
    return encode, decode
