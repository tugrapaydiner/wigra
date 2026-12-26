"""Allocate extra decoder visits among independent requests sharing a Bolt prefix."""

from copy import copy

import torch

from .loop import Readout


def instability(early, late):
    """Second-order KL cost of continuing the observed logit displacement."""
    if early.shape != late.shape or late.ndim != 2 or late.size(1) < 2:
        raise ValueError("expected two matching batch by choice matrices")
    delta = late - early
    p = late.softmax(-1)
    direction = delta - (p * delta).sum(-1, keepdim=True)
    return (p * direction.square()).sum(-1)


def choose(scores, group, extra):
    """Select an exact number of rows within each contiguous group.

    Ties follow input order. Randomize the order before inference if it
    carries information, using a permutation independent of the labels.
    """
    if (
        scores.ndim != 1
        or not len(scores)
        or group < 1
        or len(scores) % group
        or not 0 <= extra <= group
        or not scores.isfinite().all()
    ):
        raise ValueError("invalid scores or group budget")
    order = scores.reshape(-1, group).argsort(dim=1, descending=True, stable=True)
    chosen = torch.zeros_like(order, dtype=torch.bool)
    chosen.scatter_(1, order[:, :extra], True)
    return chosen.flatten()


def project(model, hidden, choices):
    """Softcapped logits for a small, common alphabet of continuation tokens."""
    rows = model.lm_head.weight[choices].float()
    cap = model.config.final_logit_softcapping
    return torch.tanh((hidden[:, 0].float() @ rows.T) / cap) * cap


class RoutedReadout(Readout):
    """Share the first 20 layers, then run one of two paths per row.

    Each batch member scores one token. All members have the same prefix
    and suffix length. Branching never writes the KV state a second time.
    """

    @torch.inference_mode()
    def __init__(self, model, cursor, ids):
        ids = torch.as_tensor(ids)
        if ids.shape != (cursor.batch, 1) or cursor.prefix.direct:
            raise ValueError("one token per request and a materialized prefix required")
        super().__init__(model, cursor, ids)
        if self.cache is not None or any(
            mask.size(0) != 1 for mask in self.mask.values()
        ):
            raise ValueError("expected shared masks and read-only attention")
        self.model = model
        self.written = cursor.seen

    def _layer(self, index, x, cursor=None):
        y = super()._layer(index, x, cursor)
        if index == 14:
            self.early = y
        return y

    @torch.inference_mode()
    def probe(self, choices):
        return tuple(
            project(self.model, self.tower.norm(x), choices)
            for x in (self.early, self.prelude)
        )

    def _tails(self):
        for pair in self.shared.values():
            for x in pair:
                yield x[..., -self.written :, :]

    def gather_bytes(self, rows, *, compact=True):
        """Largest live gathered payload, excluding index vectors and outputs."""
        small = rows * (self.prelude[0].nbytes + self.features[0].nbytes)
        if compact:
            return max(small, max(t.nbytes for t in self._tails()))
        return small + rows * sum(
            x[0].nbytes for pair in self.shared.values() for x in pair
        )

    def _finish_rows(self, indices, name, section):
        # Positions, masks and RoPE broadcast over independent requests.
        view = copy(self)
        view.prelude = self.prelude.index_select(0, indices)
        view.features = self.features.index_select(0, indices)
        view.shared = {
            kind: tuple(
                v.index_select(0, indices) if section is None else v[section]
                for v in pair
            )
            for kind, pair in self.shared.items()
        }
        return view.finish(name)

    @torch.inference_mode()
    def dispatch(self, extra, *, compact=True):
        """One depth decision per request. Return states in input order.

        The compact path temporarily reorders the request-specific suffixes
        of the attention workspace. Use one readout per concurrent caller.
        The prefix and cursor are never mutated by dispatch.
        """
        if extra.shape != (len(self.prelude),) or extra.dtype != torch.bool:
            raise ValueError("expected one Boolean depth decision per request")
        short = (~extra).nonzero(as_tuple=True)[0]
        long = extra.nonzero(as_tuple=True)[0]
        if not len(short) or not len(long):
            return self.finish("stock" if len(short) else "cycle")
        order = torch.cat((short, long))
        undo = order.argsort()
        h = torch.empty_like(self.prelude)
        moved = []
        try:
            if compact:
                # Cursor.update materializes private, concatenated KV tensors.
                # Their leading prefix is identical across all requests.
                for tail in self._tails():
                    tail.copy_(tail.index_select(0, order))
                    moved.append(tail)
            for start, idx, name in ((0, short, "stock"), (len(short), long, "cycle")):
                section = slice(start, start + len(idx)) if compact else None
                h.index_copy_(0, idx, self._finish_rows(idx, name, section))
        finally:
            for tail in moved:
                tail.copy_(tail.index_select(0, undo))
        return h

    @torch.inference_mode()
    def adaptive(self, choices, group, extra):
        mask = choose(instability(*self.probe(choices)), group, extra)
        return project(self.model, self.dispatch(mask), choices), mask
