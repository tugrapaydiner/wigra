"""Bounded-prefix generation for the text tower of Nemotron 3.5 Bolt E2B.

Global layers 4, 9 and 14 produce KV. The remaining four global layers read
layer 14 through Gemma's built-in sharing path. Sliding layers are untouched.
"""

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Gemma4ForCausalLM, Gemma4TextConfig
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.gemma4.modeling_gemma4 import (
    ALL_ATTENTION_FUNCTIONS,
    Gemma4TextRotaryEmbedding,
    apply_rotary_pos_emb,
)

SOURCES = (4, 9, 14)
WINDOW = 512


def _global_attention(
    module, query, key, value, attention_mask, *, wigra_cache=None, **kwargs
):
    if wigra_cache is not None:
        if kwargs["scaling"] != 1 or kwargs["dropout"] != 0:
            raise ValueError("invalid Bolt attention settings")
        source = min(module.layer_idx, SOURCES[-1])
        return wigra_cache.attend(source, query, key, value, attention_mask), None
    # An evicting codec can retain a different number of rows per source.
    # Removed rows precede the entire suffix, whose causal mask is unchanged.
    if attention_mask is not None:
        attention_mask = attention_mask[..., -key.shape[-2] :]
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def _configure(model):
    ALL_ATTENTION_FUNCTIONS["wigra_bolt"] = _global_attention
    for layer in model.model.layers:
        attention = layer.self_attn
        if not attention.is_sliding:
            attention.config = copy.copy(attention.config)
            attention.config._attn_implementation = "wigra_bolt"


def load(directory):
    """Map only text weights, including all source keys and values.

    No model-supplied Python is executed. The checkpoint's redundant frozen
    KV projections for consumer layers have no modules in Transformers.
    """
    root = Path(directory)
    cfg = Gemma4TextConfig(
        **json.loads((root / "config.json").read_text())["text_config"]
    )
    if (
        cfg.num_kv_shared_layers,
        cfg.num_key_value_heads,
        cfg.sliding_window,
        cfg.per_layer_config[SOURCES[0]].head_dim,
        cfg.num_hidden_layers,
    ) != (20, 1, WINDOW, 512, 35):
        raise ValueError("unexpected Bolt configuration")
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Gemma4ForCausalLM(cfg)
    prefix = "model.language_model."
    weights = {}
    with safe_open(root / "model-00001-of-00001.safetensors", framework="pt") as f:
        for name in sorted(f.keys()):
            if name.startswith(prefix):
                weights["model." + name[len(prefix) :]] = f.get_tensor(name)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    model.load_state_dict(weights, strict=True, assign=True)
    # Recreate the non-persistent buffers that are absent from safetensors.
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(cfg)
    for emb in (model.model.embed_tokens, model.model.embed_tokens_per_layer):
        emb.embed_scale = torch.tensor(emb.scalar_embed_scale)
    if any(buf.is_meta for buf in model.buffers()):
        raise RuntimeError("unmaterialized model buffer")
    _configure(model)
    return model.eval(), AutoTokenizer.from_pretrained(root, local_files_only=True)


class DenseKV:
    """Global-prefix storage contract shared by all codecs."""

    def __init__(self, pairs):
        self.pairs = pairs
        self.nbytes = sum(x.nbytes for x in pairs.values())

    def read(self, layer):
        return self.pairs[layer]

    def length(self, layer):
        return self.pairs[layer].shape[1]


@dataclass
class Prefix:
    """Immutable prompt data, without consumer copies of shared states."""

    length: int
    local: dict
    global_kv: object
    direct: bool = False

    @property
    def nbytes(self):
        return self.global_kv.nbytes + sum(x.nbytes for x in self.local.values())


class _Probes:
    """Collect the last causal queries after RoPE, before attention."""

    def __init__(self, n):
        self.n = n
        self.outputs = {i: [] for i in SOURCES}

    def register(self, attention):
        layer = attention.layer_idx
        index = min(layer, SOURCES[-1])
        pos = []

        def before(module, args, kwargs):
            cos, sin = kwargs["position_embeddings"]
            pos[:] = [cos[:, -self.n :], sin[:, -self.n :]]

        def after(module, args, output):
            x = apply_rotary_pos_emb(output[:, -self.n :], *pos, unsqueeze_dim=2)
            self.outputs[index].append(x[0].float().contiguous())
            pos.clear()

        return [
            attention.register_forward_pre_hook(before, with_kwargs=True),
            attention.q_norm.register_forward_hook(after),
        ]


@torch.inference_mode()
def prefill(model, ids, observe=16):
    """Run standard dense prefill once. Observation has access only to ids."""
    if not 0 < observe <= len(ids):
        raise ValueError("invalid observation length")
    probes = _Probes(observe)
    hooks = []
    for block in model.model.layers:
        attn = block.self_attn
        if not attn.is_sliding:
            hooks.extend(probes.register(attn))
    try:
        out = model.model(input_ids=torch.as_tensor(ids).long()[None], use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    local, global_kv = {}, {}
    for i, layer in enumerate(out.past_key_values.layers):
        if not layer.is_initialized:
            continue
        pair = torch.stack((layer.keys[0, 0], layer.values[0, 0]))
        if i in SOURCES:
            global_kv[i] = pair
        else:
            # Sever views into the unbounded prefill activations.
            local[i] = pair[:, -(WINDOW - 1) :].contiguous()
    if len(local) != 12 or tuple(global_kv) != SOURCES:
        raise RuntimeError("unexpected KV sharing")
    query = {i: torch.cat(q, dim=1) for i, q in probes.outputs.items()}
    return Prefix(len(ids), local, DenseKV(global_kv)), query


class Cursor:
    """Single-stream or batched continuations from a compressed prompt.

    Only new tokens are retained exactly. A cursor has a fixed continuation
    limit. Prefix tensors are either temporary inputs to SDPA or read directly
    through the packed attention interface.
    """

    def __init__(self, prefix, limit, batch=1):
        if limit < 1 or batch < 1:
            raise ValueError("invalid continuation capacity")
        self.prefix = prefix
        self.limit = limit
        self.batch = batch
        self.seen = 0
        self.tail = {}
        for i in (*prefix.local, *SOURCES):
            width = 512 if i in SOURCES else 256
            self.tail[i] = torch.empty(
                (2, batch, 1, limit, width), dtype=torch.bfloat16
            )

    @property
    def nbytes(self):
        return self.prefix.nbytes + sum(t.nbytes for t in self.tail.values())

    def get_seq_length(self, layer_idx=0):
        return self.prefix.length + self.seen

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        end = self.seen + key_states.shape[-2]
        if end > self.limit:
            raise ValueError("continuation exceeds capacity")
        tail = self.tail[layer_idx]
        tail[0, :, :, self.seen : end] = key_states
        tail[1, :, :, self.seen : end] = value_states
        if layer_idx in SOURCES:
            if self.prefix.direct:
                return tail[0, :, :, :end], tail[1, :, :, :end]
            base = self.prefix.global_kv.read(layer_idx)
            begin = 0
        else:
            base = self.prefix.local[layer_idx]
            begin = max(0, self.seen - (WINDOW - 1))
            keep = max(0, WINDOW - 1 - self.seen)
            base = base[:, max(0, base.shape[1] - keep) :]
        pair = torch.cat(
            (
                base[:, None, None].expand(-1, self.batch, -1, -1, -1),
                tail[:, :, :, begin:end],
            ),
            dim=3,
        )
        return pair[0], pair[1]

    @torch.inference_mode()
    def inputs(self, model, ids):
        """Prepare a suffix call without committing any tokens."""
        ids = torch.as_tensor(ids, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or len(ids) != self.batch:
            raise ValueError("wrong batch shape")
        n = ids.shape[-1]
        if n < 1 or self.seen + n > self.limit:
            raise ValueError("invalid continuation length")
        pos = self.get_seq_length()
        global_lengths = {self.prefix.global_kv.length(i) for i in SOURCES}
        special = self.prefix.direct or len(global_lengths) != 1
        if (
            special
            and model.model.layers[SOURCES[0]].self_attn.config._attn_implementation
            != "wigra_bolt"
        ):
            raise ValueError("use wigra.bolt.load for direct or variable-length codecs")

        def mask(past, window=None):
            distance = past + torch.arange(n)[:, None] - torch.arange(n + past)[None]
            valid = distance >= 0
            if window:
                valid &= distance < window
            return valid[None, None]

        masks = {
            "full_attention": mask(max(global_lengths) + self.seen),
            "sliding_attention": mask(min(pos, WINDOW - 1), WINDOW),
        }
        return {
            "input_ids": ids,
            "attention_mask": masks,
            "position_ids": torch.arange(pos, pos + n)[None],
            "past_key_values": self,
            "wigra_cache": self.prefix.global_kv if self.prefix.direct else None,
            "use_cache": True,
        }

    @torch.inference_mode()
    def hidden(self, model, ids):
        args = self.inputs(model, ids)
        out = model.model(**args)
        self.seen += args["input_ids"].shape[-1]
        return out.last_hidden_state


@torch.inference_mode()
def logits(model, hidden):
    """Apply Bolt's tied projection and softcap in the model dtype."""
    z = model.lm_head(hidden)
    cap = model.config.final_logit_softcapping
    return (torch.tanh(z / cap) * cap).float()
