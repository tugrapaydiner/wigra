"""Fit query-weighted RoPE-pair codebooks to Bolt's global prefix sources."""

import argparse
from pathlib import Path

import torch
from _wigra_pairs import learn

from bench.assets import BOLT
from bench.corpus import streams
from wigra.bolt import SOURCES, load, prefill
from wigra_pairs import WIDTHS


@torch.inference_mode()
def activations(model, ids):
    """Retain normalized keys before RoPE and pool every consumer's query energy."""
    keys = {}
    energy = {i: torch.zeros(256, dtype=torch.float64) for i in SOURCES}
    count = {i: 0 for i in SOURCES}
    hooks = []
    for block in model.model.layers:
        attn = block.self_attn
        if attn.is_sliding:
            continue
        index = attn.layer_idx
        source = min(index, SOURCES[-1])

        def record_query(module, inputs, y, i=source):
            if y.shape[0:2] != (1, len(ids)) or y.shape[-1] != 512:
                raise ValueError("expected global queries")
            power = y.float().square().sum((0, 1, 2), dtype=torch.float64)
            energy[i] += power.view(2, 256).sum(0)
            count[i] += y.shape[-2]

        def record_key(module, inputs, y, i=source):
            if y.shape != (1, len(ids), 1, 512) or i in keys:
                raise ValueError("unexpected global key")
            keys[i] = y[0, :, 0].clone()

        if index in SOURCES:
            hooks.append(attn.k_norm.register_forward_hook(record_key))
        hooks.append(attn.q_norm.register_forward_hook(record_query))
    try:
        prefill(model, ids, observe=1)
    finally:
        for hook in hooks:
            hook.remove()
    if (
        tuple(keys) != SOURCES
        or not count[4]
        or count[9] != count[4]
        or count[14] != 5 * count[4]
    ):
        raise ValueError("incomplete global projections")
    return torch.stack(list(keys.values())), torch.stack(list(energy.values()))


def collect(root):
    model, tokenizer = load(root / BOLT)
    windows = streams(
        root,
        "train",
        lambda s: tokenizer.encode(s, add_special_tokens=False),
        2048,
        16,
        bos=tokenizer.bos_token_id,
    )
    inputs = []
    power = []
    for unit, ids in windows:
        k, q = activations(model, ids)
        inputs.append(k)
        power.append(q)
        print("calibrated", unit, flush=True)
    keys = torch.cat(inputs, dim=1)
    sensitivity = torch.stack(power).sum(0) / keys.shape[1]
    if keys.shape != (3, 32768, 512) or not (
        keys.isfinite().all() and sensitivity.isfinite().all()
    ):
        raise ValueError("incomplete calibration")
    return {"keys": keys, "energy": sensitivity}


def codebooks(raw):
    keys = raw["keys"]
    if keys.shape != (3, 32768, 512) or keys.dtype != torch.bfloat16:
        raise ValueError("expected the fitted pre-RoPE keys")
    power = raw["energy"]
    if power.shape != (3, 256) or not (power.isfinite().all() and (power >= 0).all()):
        raise ValueError("invalid query energy")
    pts = (
        keys.float()
        .reshape(3, -1, 2, 256)
        .permute(0, 3, 1, 2)
        .reshape(768, -1, 2)
        .contiguous()
    )
    tables = {}
    errors = []
    for b in WIDTHS:
        rows = []
        values = []
        for begin in range(0, 768, 64):
            centers, cost = learn(
                pts[begin : begin + 64].numpy(), b, 4, 100, 87315 + 1024 * b + begin
            )
            rows.append(torch.from_numpy(centers))
            values.append(torch.from_numpy(cost))
            print("fitted", b, "bits through pair", begin + 64, flush=True)
        tables[b] = torch.cat(rows).view(3, 256, 1 << b, 2)
        errors.append(torch.cat(values).view(3, 256))
    return {"energy": power, "centers": tables, "errors": torch.stack(errors, dim=-1)}


def fit(data, destination):
    result = codebooks(collect(data))
    with destination.open("xb") as out:
        torch.save(result, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.data, args.out)
