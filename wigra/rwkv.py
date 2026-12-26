"""CPU inference for RWKV-7 G1n with interchangeable matrix memories.

The implementation follows the time-mixing and channel-mixing equations of
Peng et al. (2025), arXiv:2503.14456. It reads the RWKV safetensors mapping.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


class Trie:
    """Greedy byte tokenizer for the RwkvTrie vocabulary in tokenizer.json."""

    def __init__(self, path):
        model = json.loads(Path(path).read_text())["model"]
        if model["type"] != "RwkvTrie":
            raise ValueError("expected an RWKV byte trie")
        words = model["vocab"]
        alphabet = {ch: idx - 1 for ch, idx in words.items() if 1 <= idx <= 256}
        self.id_to_bytes = {0: b"<|endoftext|>"}
        self.tree = {}
        for word, idx in words.items():
            if idx == 0:
                continue
            node = self.tree
            token = bytes(alphabet[ch] for ch in word)
            self.id_to_bytes[idx] = token
            for b in token:
                node = node.setdefault(b, {})
            node[None] = idx

    def encode(self, text):
        raw = text.encode()
        out = []
        start = 0
        while start < len(raw):
            node = self.tree
            j = start
            while j < len(raw) and raw[j] in node:
                node = node[raw[j]]
                j += 1
                if None in node:
                    end, idx = j, node[None]
            out.append(idx)
            start = end
        return out

    def decode(self, ids):
        return b"".join(self.id_to_bytes[int(i)] for i in ids).decode(errors="replace")


def _mat(x, weight):
    return (x.to(weight.dtype) @ weight).float()


def _linear(x, weight):
    return F.linear(x.to(weight.dtype), weight).float()


class RWKV7:
    """One stateful CPU stream. Matrix multiplies use the checkpoint dtype.

    A factory receives a layer index and returns an object implementing
    affine(q, k, v, decay, left, right). All layers, including layer zero,
    use this memory on every token starting from an empty state.
    """

    def __init__(self, directory, factory):
        root = Path(directory)
        self.config = json.loads((root / "config.json").read_text())
        cfg = self.config
        self.h, self.d = cfg["num_attention_heads"], cfg["head_size"]
        self.width, self.layers = cfg["hidden_size"], cfg["num_hidden_layers"]
        if cfg["architecture_version"] != "rwkv7" or self.d * self.h != self.width:
            raise ValueError("expected RWKV-7 weights")
        self.weights = {}
        for f in sorted(root.glob("model-*-of-*.safetensors")):
            self.weights.update(load_file(f))
        self.tokenizer = Trie(root / "tokenizer.json")
        self.shift = torch.zeros(self.layers, 2, self.width)
        self.set_memory(factory)
        self.observe = None

    def set_memory(self, factory):
        self.shift.zero_()
        # Layers run sequentially. Share temporary storage by compatible
        # shape, keeping every layer's packed states and parameters private.
        self.memory = []
        self.workspace_bytes = 0
        owners = []
        for i in range(self.layers):
            cell = factory(i)
            self.memory.append(cell)
            if hasattr(cell, "workspace_bytes"):
                if hasattr(cell, "share_workspace") and any(
                    type(cell) is type(peer) and cell.share_workspace(peer)
                    for peer in owners
                ):
                    continue
                self.workspace_bytes += cell.workspace_bytes
                owners.append(cell)

    def reset(self):
        self.shift.zero_()
        for cell in self.memory:
            cell.reset()

    def _norm(self, x, prefix):
        w = self.weights
        return F.layer_norm(
            x,
            (self.width,),
            w[prefix + ".weight"].float(),
            w[prefix + ".bias"].float(),
            self.config["layer_norm_epsilon"],
        )

    def _shift(self, x, i, branch):
        old = self.shift[i, branch]
        diff = torch.cat((old[None], x[:-1])) - x
        old.copy_(x[-1])
        return diff

    def _attention(self, x, i, first):
        prefix = f"model.layers.{i}.linear_attn."

        def w(name):
            return self.weights[prefix + name]

        def heads(t):
            return t.reshape(len(x), self.h, self.d)

        shift = self._shift(x, i, 0)

        def mix(code):
            return x + shift * w("x_" + code)

        def low_rank(code, activation=lambda z: z):
            z = _mat(mix(code), w(code + "1"))
            return _mat(activation(z), w(code + "2"))

        q = heads(_linear(mix("r"), w("r_proj.weight")))
        k = heads(_linear(mix("k"), w("k_proj.weight")))
        value = _linear(mix("v"), w("v_proj.weight"))
        if i == 0:
            first = value
        else:
            value = torch.lerp(value, first, (w("v0") + low_rank("v")).sigmoid())
        v = heads(value)
        # exp(-exp(-softplus(-z)-0.5)) = exp(-exp(-0.5)*sigmoid(z))
        decay = heads(
            torch.exp(-math.exp(-0.5) * (w("w0") + low_rank("w", torch.tanh)).sigmoid())
        )
        rate = heads((w("a0") + low_rank("a")).sigmoid())
        direction = F.normalize(k * w("k_k").view(self.h, self.d), dim=-1)
        k = k * (1 + (rate - 1) * w("k_a").view(self.h, self.d))
        args = (q, k, v, decay, -direction * rate, direction)
        gate = low_rank("g", torch.sigmoid)
        cell = self.memory[i]
        arrays = tuple(a.contiguous().numpy() for a in args)
        if getattr(cell, "uses_gate", False):
            y = cell.conditioned(*arrays, heads(gate).contiguous().numpy())
        else:
            y = cell.affine(*arrays)
        y = torch.from_numpy(y).view(len(x), self.width)
        if self.observe is not None:
            self.observe(i, args, heads(y), heads(gate))
        y = F.group_norm(
            y,
            self.h,
            w("g_norm.weight").float(),
            w("g_norm.bias").float(),
            self.config["group_norm_epsilon"],
        )
        bonus = (q * k * w("r_k")).sum(-1, keepdim=True) * v
        out = (y + bonus.flatten(1)) * gate
        return _linear(out, w("o_proj.weight")), first

    @torch.inference_mode()
    def hidden(self, ids):
        ids = torch.as_tensor(ids, dtype=torch.long)
        if ids.ndim != 1 or not ids.numel():
            raise ValueError("a nonempty 1-D token sequence is required")
        x = F.embedding(ids, self.weights["model.embed_tokens.weight"]).float()
        x = self._norm(x, "model.embedding_norm")
        first = None
        for i in range(self.layers):
            prefix = f"model.layers.{i}."
            update, first = self._attention(
                self._norm(x, prefix + "input_layernorm"), i, first
            )
            x = x + update
            z = self._norm(x, prefix + "post_attention_layernorm")
            z = z + self._shift(z, i, 1) * self.weights[prefix + "mlp.x_k"]
            z = _linear(z, self.weights[prefix + "mlp.key.weight"]).relu().square()
            x = x + _linear(z, self.weights[prefix + "mlp.value.weight"])
        return self._norm(x, "model.norm")

    @torch.inference_mode()
    def logits(self, hidden):
        return _linear(hidden, self.weights["lm_head.weight"])
