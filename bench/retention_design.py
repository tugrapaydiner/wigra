"""Analysis contract for the two predeclared C4 comparisons.

Keep the accepted score layout and comparator groups independent of the
model runners. This module and the table checks do not load model code.
"""

from bench.retention_stats import Plan

QUALITY = {
    "rwkv": "de3ff6965030e3907a1c1ee59c8b43372fe0e9064a5ed891bf3d494d1f921696",
    "bolt": "0e62e935213e86acbe2d7066c5d16af8a19e87c9bfe27523e5dd0eb1b499d4b1",
}
COLUMNS = (
    "model",
    "task",
    "index",
    "unit",
    "method",
    "state",
    "common",
    "products",
    "reconstruct",
    "transitions",
    "comparisons",
    "tokens",
    "nll",
    "kl",
    "kl_tail",
    "correct",
    "agree",
    "changed",
    "unchanged",
    "stale",
    "restricted",
    "changed_mask",
    "hit_mask",
    "stale_mask",
    "restricted_mask",
)
PLANS = {
    "rwkv": Plan(
        "rwkv",
        "calibrated",
        ("pace", "step4", "branch16x8", "adaptive16x8", "causal16x8", "planes"),
        ("graph", "equal", "fixed"),
        ("energy", "isotropic"),
    ),
    "bolt": Plan(
        "bolt",
        "balanced",
        (
            "kivi32",
            "kivi64",
            "turbo3sink",
            "guarded",
            "guardrate",
            "shapequota",
            "seal",
            "pairs",
            "pairs3",
        ),
        ("frozen", "locked"),
        ("prior", "unscaled", "prior_bal", "pooled", "constant"),
    ),
}
REFERENCE = {"rwkv": "fixed", "bolt": "prior_bal"}
REPLICATE = {"text": 16, "records": 16}
FITS = {
    "rwkv": (
        "calibration.npz",
        "energy.npz",
        "forecast.npz",
        "stepquant.npz",
        "quotas-16-compactx8.npz",
        "center4.npz",
    ),
    "bolt": ("transform.pt", "response.pt", "empirical.pt", "pairs.pt"),
}
