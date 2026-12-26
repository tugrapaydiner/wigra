"""Use prefix probes to shape coefficient errors without changing the payload."""

import torch

from .quant import Codes, book, quantize, rotate


def weights(live, mix, n, sinks):
    """Normalize token sensitivities separately in each feature."""
    if not 0 <= mix <= 1 or live.shape[0] != n - sinks:
        raise ValueError("invalid probe mixture or sink count")
    scaled = live.T / live.mean(0)[:, None].clamp_min(1.0e-26)
    score = (1.0 - mix + mix * scaled).clamp_max(2.0)
    result = torch.nn.functional.pad(score, (sinks, 0))
    return result / result.mean(1, keepdim=True).clamp_min(1.0e-20)


def refine(codes, target, price):
    """Reassign codes and scales only if they improve the weighted fit."""
    bits = codes.bits
    _, cuts = book(target.shape[1], bits)

    def loss(y):
        return (price * (y - target).square()).sum(1, keepdim=True)

    decoded = rotate(codes.decode(), False, True)
    best = codes.data
    scale = codes.norms
    best_error = loss(decoded)

    def solve(current, y):
        nonlocal best, scale, best_error
        # Compute the best continuous multiplier. Evaluate the actual
        # rounded scale at the decoder before accepting the candidate.
        temp = price * y
        opt = (temp * target).sum(1, keepdim=True) / (temp * y).sum(
            1, keepdim=True
        ).clamp_min(1.0e-24)
        levels = (current.norms.float() * opt).clamp(0.0, 65504.0).half()
        trial = Codes(bits, current.data, levels)
        fit = rotate(trial.decode(), False, True)
        err = loss(fit)
        accepted = err < best_error
        best_error = torch.where(accepted, err, best_error)
        best = torch.where(accepted, trial.data, best)
        scale = torch.where(accepted, levels, scale)
        return torch.where(accepted, fit, y)

    baseline = solve(codes, decoded)
    step = (baseline - target) * (price - 1.0)
    norm = scale
    for amount in (0.5, 1.0):
        proposal = rotate(target - amount * step, False) / norm.float().clamp_min(
            1.0e-15
        )
        raw = torch.from_numpy(
            quantize(proposal.contiguous().numpy(), cuts.numpy(), bits)
        )
        candidate = Codes(bits, raw, norm)
        solve(candidate, rotate(candidate.decode(), False, True))
    return Codes(bits, best, scale)
