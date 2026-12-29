"""Reconstruct retained bytes and arithmetic allowances from C4 score tables."""

from collections import defaultdict

from bench.retention_rows import require

# Per-layer peak storage and product bounds for the published 32-head layouts.
RECURRENT = {
    "dense": (32 * 64 * 64 * 4, 0),
    "pace": (73728, 1220608),
    "step4": (73728, 1900544),
    "branch16x8": (73704, 1596888),
    "adaptive16x8": (73704, 1596888),
    "causal16x8": (73704, 1618904),
    "planes": (73677, 1990256),
    **{
        name: (73677, 2096534)
        for name in ("graph", "equal", "fixed", "energy", "isotropic", "calibrated")
    },
}
WIDTHS = tuple(f"width{b}" for b in range(7))
ALLOC = (
    "index",
    "unit",
    "method",
    "layer",
    "part",
    "rank",
    "planes",
    *WIDTHS,
    "gain_min",
    "gain_max",
    "gain_deviation",
)
WORDS = ("method", "part")
SOURCES = (4, 9, 14)
PLAIN = ("frozen", "prior", "unscaled")
SCALED = ("balanced", "locked", "prior_bal", "pooled", "constant")


def bundle(r):
    return tuple(
        r[k] for k in ("state", "products", "reconstruct", "transitions", "comparisons")
    )


def path(size, count, bits):
    width = ((count + 15) // 16) * 16
    sites = width * (size + 32)
    states = 1024 >> bits
    return sites, (1024 - states) * sites + (states - 1) * width


def allocation(n, name, rows, replica):
    """Use only width frequencies, token gain summaries and public dimensions."""
    scaled = name in SCALED
    require(scaled or name in PLAIN, "unexpected width table")
    overhead = 6 * (13 * 512 + (2 * n if scaled else 0))
    planes = (1200 * n - overhead) // (n // 8)
    minimum, spill = divmod(9 * planes // 10, 6)
    tally = inactive = sites = compares = 0
    for j, key in enumerate((k, role) for k in SOURCES for role in ("key", "value")):
        r = rows[key]
        hist = [r[w] for w in WIDTHS]
        require(sum(hist) == 512 and r["rank"] == 512 - hist[0], "direction count")
        s = sum(b * c for b, c in enumerate(hist))
        require(
            s == r["planes"] and s >= minimum + int(j < spill), "incorrect field floors"
        )
        lo, hi, avg = r["gain_min"], r["gain_max"], r["gain_deviation"]
        require(
            0.25 <= lo <= hi <= 4 and 0 <= avg <= max(abs(1 - hi), abs(1 - lo)),
            "invalid token gains",
        )
        require(
            lo == hi == 1 and avg == 0 or scaled and name != "constant",
            "unexpected scaling",
        )
        tally += s
        inactive += hist[0]
        for bits, count in enumerate(hist[1:], 1):
            u, c = path(n, count, bits)
            sites += u
            compares += c
    require(tally == planes, "different total precision")
    size = overhead - 2 * inactive + tally * (n // 8)
    if replica:
        return size, 0, 0, 0, 0
    d = 512
    q = 0 if name in ("frozen", "prior", "prior_bal") else 8 * 56
    enc = (
        6 * n * d * (d + 24)
        + q * (4 * n * d + d * d + 24 * n + 16 * d + 128)
        + 127 * sites
    )
    read = 6 * n * d * (d + 4)
    if scaled:
        enc += q * (n * d + 8 * d + 8 * n) + 6 * (34 * d * n + 48 * n + 56 * d)
        enc += 8 * 6 * d if name == "locked" else 0
        read += 6 * d * n
    return size, enc, read, 1024 * sites, compares


def other(n, name, size):
    d = 512
    if name == "dense":
        return 6 * n * d * 2, 0, 0, 0, 0
    if name == "seal":
        m = n - 4
        size = 3 * (16 * d + 6 * m * d // 8 + 4 * m + ((m + 127) // 128) * (d + 4))
        sites, comparisons = path(d, m, 3)
        return (
            size,
            6 * (24 * m * d + 127 * sites),
            30 * m * d,
            6 * 1024 * sites,
            6 * comparisons,
        )
    if name in ("pairs", "pairs3"):
        # Sums of the numbers of fitted 2D centers at the two operating points.
        bits, centers, group, span = (
            (3149, 58562, 64, 72) if name == "pairs" else (4608, 120584, 16, 8)
        )
        exact = span * n // 1024
        m = n - exact
        size = 4 * exact * 3 * d + bits * m // 8 + 3 * m * (d // 4 + 2 * d // group)
        return size, 2 * m * centers + 18 * m * d, 18 * m * d, 0, 0
    if name in ("kivi32", "kivi64", "turbo3sink"):
        group = 1 if name == "turbo3sink" else int(name[4:])
        width = 194 if group == 1 else d // 4 + 4 * d // group
        exact = ((200 - width) * n // (2 * d - width)) // group * group
        size = 6 * ((n - exact) * width + exact * 2 * d)
        if group > 1:
            return size, 48 * n * d, 24 * n * d, 0, 0
    else:
        require(name in ("guarded", "guardrate", "shapequota"), "unknown cache layout")
        # No width histogram is recorded for the older scalar direction codecs.
        saved = 1200 * n - size
        planes = (1200 * n - 6 * 13 * d) // (n // 8)
        require(
            saved % 2 == 0 and 0 <= saved <= 2 * (6 * d - (planes + 5) // 6),
            "invalid row scales",
        )
    refined = name == "shapequota"
    q = 56 * ((13 + n // 1024) if refined else 16 if name == "guarded" else 0)
    enc = 6 * n * d * (d + (96 if refined else 32))
    enc += q * ((4 + int(refined)) * n * d + d * d + 24 * n + 16 * d + 128)
    return size, enc, 6 * n * d * (d + 8), 0, 0


def check(records, allocations=(), *, replica=False):
    """Validate every native row and every replica payload without recalibration."""
    index = defaultdict(dict)
    for r in allocations:
        slot = r["unit"], r["method"]
        key = r["layer"], r["part"]
        require(key not in index[slot], "repeated field")
        index[slot][key] = r
    constant = {}
    for method, tasks in records.items():
        for task, values in tasks.items():
            n = 1024 if task == "text" else 2048
            for r in values:
                if r["model"] == "rwkv":
                    if replica and method != "dense":
                        require(r["state"] <= 24 * 73677, "replica layout overflow")
                        continue
                    size, cost = RECURRENT[method]
                    expected = (size * 24, cost, 0, 0, 0)
                elif method in PLAIN + SCALED:
                    fields = index.pop((r["unit"], method), {})
                    require(
                        len(fields) == 6
                        and all(v["index"] == r["index"] for v in fields.values()),
                        "missing fields",
                    )
                    expected = allocation(n, method, fields, replica)
                    if method in ("frozen", "locked"):
                        shape = tuple(
                            sorted(
                                (k, tuple(v[w] for w in WIDTHS))
                                for k, v in fields.items()
                            )
                        )
                        require(
                            shape == constant.setdefault((task, method), shape),
                            "changed training widths",
                        )
                else:
                    expected = other(n, method, r["state"])
                require(
                    bundle(r) == expected, f"incorrect work or storage for {method}"
                )
    require(not index, "orphaned allocation")
