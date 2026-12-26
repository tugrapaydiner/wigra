"""Fit the two tied-depth gates on dense WikiText training states only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from wigra.bolt import Cursor, load, prefill
from wigra.loop import Readout

from .assets import BOLT
from .tasks import wiki


@torch.inference_mode()
def fit(model, tokenizer, data):
    """Project the original layer-29 state onto the two anchored proposals."""
    gates = {"anchor": "fold", "anchor_pair": "fold_pair"}
    moments = {key: torch.zeros((2, 1536), dtype=torch.float64) for key in gates}
    prefix, _ = prefill(model, [tokenizer.bos_token_id], observe=1)
    for sample in wiki(data, tokenizer, "train", 1024, 12, 64):
        if sample.prefix[0] != tokenizer.bos_token_id:
            raise ValueError("unexpected start token")
        # Use the first 128 content tokens from the same calibration articles.
        state = Readout(model, Cursor(prefix, 128), sample.prefix[1:129])
        source = state.prelude.double()
        update = state.middle("stock").double() - source
        for name, policy in gates.items():
            delta = state.middle(policy).double() - source
            moments[name][0] += (delta * update).sum((0, 1))
            moments[name][1] += delta.square().sum((0, 1))
        print("article", sample.unit, flush=True)
    return {
        key: (a / b.clamp_min(1e-30)).clamp(0, 1).float().numpy()
        for key, (a, b) in moments.items()
    }


def read(data):
    with np.load(data / "anchor.npz", allow_pickle=False) as fitted:
        gates = {k: torch.from_numpy(v) for k, v in fitted.items()}
    if set(gates) != {"anchor", "anchor_pair"} or any(
        v.shape != (1536,)
        or v.dtype != torch.float32
        or not torch.all((0 <= v) & (v <= 1))
        for v in gates.values()
    ):
        raise ValueError("invalid gate")
    return gates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    tower, tok = load(args.data / BOLT)
    values = fit(tower, tok, args.data)
    with (args.data / "anchor.npz").open("xb") as dest:
        np.savez(dest, **values)
