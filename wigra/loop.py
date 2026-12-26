"""Recurrent depth over Bolt's read-only shared-KV decoder layers."""

from dataclasses import dataclass

import torch

CORE = tuple(range(20, 25))
NEXT = tuple(range(25, 30))
CODA = tuple(range(30, 35))


@dataclass(frozen=True)
class Path:
    # One group is one residual step. A half step averages its input
    # and output only once, even if the group comprises several layers.
    groups: tuple
    damped: bool
    folded: bool
    anchored: bool = False

    @property
    def coda(self):
        return CODA if self.folded else NEXT + CODA

    @property
    def schedule(self):
        blocks = tuple(i for group in self.groups for i in group)
        return tuple(range(20)) + blocks + self.coda


_cycle = tuple((i,) for i in CORE) * 2
_pairs = tuple((i,) for i in CORE for _ in range(2))
PATHS = {
    "stock": Path((CORE,), False, False),
    "fold": Path((CORE, CORE), False, True),
    "fold_pair": Path(_pairs, False, True),
    "anchor": Path((CORE, CORE), False, True, True),
    "anchor_pair": Path(_pairs, False, True, True),
    "repeat": Path((CORE, CORE), False, False),
    "block": Path((CORE, CORE), True, False),
    "cycle": Path(_cycle, True, False),
    "pair": Path(_pairs, True, False),
}


class Readout:
    """Transient prelude output for one suffix, reusable across depth schedules.

    Every token is committed to the KV cursor exactly once, in the prelude.
    All later queries read the last shared local and global sources. Release
    this workspace before advancing the same cursor again.
    """

    @torch.inference_mode()
    def __init__(self, model, cursor, ids, *, _prime=False):
        tower = model.model
        if model.training or len(tower.layers) != 35:
            raise ValueError("expected the frozen Bolt text tower")
        for i, layer in enumerate(tower.layers):
            attn = layer.self_attn
            if attn.is_kv_shared_layer != (i >= 15) or attn.is_sliding != (i % 5 != 4):
                raise ValueError("incompatible Bolt sharing pattern")

        args = cursor.inputs(model, ids)
        tokens = args["input_ids"]
        pos = args["position_ids"]
        x = tower.embed_tokens(tokens)
        inputs = tower.get_per_layer_inputs(tokens, x)
        self.features = tower.project_per_layer_inputs(x, inputs)
        self.tower = tower
        self.position = pos
        self.rope = {k: tower.rotary_emb(x, pos, k) for k in tower.unique_layer_types}
        self.mask = args["attention_mask"]
        self.shared = {}
        self.cache = args["wigra_cache"]
        for i in range(15 if _prime else 20):
            x = self._layer(i, x, cursor)
        cursor.seen += tokens.shape[1]
        if _prime:
            return
        self.prelude = x

    def _layer(self, index, x, cursor=None):
        kind = self.tower.config.layer_types[index]
        return self.tower.layers[index](
            x,
            self.features[:, :, index, :],
            shared_kv_states=self.shared,
            position_embeddings=self.rope[kind],
            attention_mask=self.mask[kind],
            position_ids=self.position,
            past_key_values=cursor,
            wigra_cache=self.cache,
            use_cache=True,
        )

    @torch.inference_mode()
    def middle(self, name):
        """Return the state just before layer 30, before any anchor."""
        path = PATHS[name]
        x = self.prelude
        for group in path.groups:
            base = x
            for i in group:
                x = self._layer(i, x)
            if path.damped:
                x = torch.lerp(base.float(), x.float(), 0.5).to(x.dtype)
        if not path.folded:
            for i in NEXT:
                x = self._layer(i, x)
        return x

    @torch.inference_mode()
    def finish(self, name, gates=None):
        path = PATHS[name]
        x = self.middle(name)
        if path.anchored:
            if gates is None or name not in gates:
                raise ValueError("missing prelude gate")
            x = torch.lerp(self.prelude.float(), x.float(), gates[name]).to(x.dtype)
        for i in CODA:
            x = self._layer(i, x)
        return self.tower.norm(x)


def prime(model, cursor, ids):
    """Commit known tokens whose logits will never be requested.

    Only layers 0 through 14 write KV. Skipping all consumers preserves
    exactly the same cache for subsequent queries in this model.
    """
    Readout(model, cursor, ids, _prime=True)


def hidden(model, cursor, ids, name="cycle", *, gates=None):
    """Update one continuation once and apply a fixed depth schedule."""
    if name not in PATHS:
        raise ValueError("unknown depth schedule")
    if PATHS[name].anchored and (gates is None or name not in gates):
        raise ValueError("missing prelude gate")
    return Readout(model, cursor, ids).finish(name, gates)


def folded_probes(probes):
    """Price a folded core with the same number of dense prefix queries.

    Layer 24 is read twice and layer 29 is skipped. Use the first visit's
    queries as a causal proxy for the second. The remaining probes and the
    calibration prior are unchanged.
    """
    q = probes[14]
    if q.ndim != 3 or q.shape[1:] != (40, 512):
        raise ValueError("expected five groups of eight global query heads")
    repeated = q.clone()
    repeated[:, 24:32] = q[:, 16:24]
    return {**probes, 14: repeated}
