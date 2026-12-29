"""Paired likelihoods and record outcomes for the C4 workloads."""

import csv
from dataclasses import dataclass, fields
from math import isfinite

import torch


@dataclass(frozen=True)
class Score:
    tokens: int
    nll: float
    kl: float
    kl_tail: float
    correct: int
    agree: int
    changed: int
    unchanged: int
    stale: int
    restricted: int
    changed_mask: str
    hit_mask: str
    stale_mask: str
    restricted_mask: str


def _bits(mask):
    return "".join("1" if b else "0" for b in mask.tolist())


class Teacher:
    """Compare each method with an uncompressed run in the same model.

    The caller supplies full-vocabulary logits for the requested token
    positions only. The reference is stored in blocks to keep temporary
    arrays independent of the number of methods.
    """

    def __init__(self, trial):
        self.labels = torch.tensor(trial.targets, dtype=torch.long)
        self.choices = torch.tensor(trial.candidates, dtype=torch.long)
        self.previous = torch.tensor(trial.previous, dtype=torch.long)
        self.reference = []
        self.ready = False
        if len(self.choices):
            if (
                len(self.labels) != 8
                or len(self.previous) != 8
                or int((self.previous >= 0).sum()) != 4
                or len(self.choices.unique()) != 26
                or len(self.choices) != 26
                or not torch.isin(self.labels, self.choices).all()
                or not torch.isin(self.previous[self.previous >= 0], self.choices).all()
                or (self.previous == self.labels).any()
            ):
                raise ValueError("invalid correction probes")
        elif len(self.labels) not in (64, 512) or len(self.previous):
            raise ValueError("invalid continuation")

    @torch.inference_mode()
    def evaluate(self, blocks, *, dense=False):
        if self.ready == dense or (dense and self.reference):
            raise ValueError("score the teacher once and before any alternatives")
        total = 0
        predictions, conditional, agreement = [], [], 0
        losses, divergences = [], []
        for j, logits in enumerate(blocks):
            if logits.ndim != 2 or not len(logits):
                raise ValueError("expected nonempty logits blocks")
            scores = logits.double().log_softmax(-1)
            prediction = scores.argmax(-1)
            if dense:
                self.reference.append((scores, prediction))
            if j >= len(self.reference) or scores.shape != self.reference[j][0].shape:
                raise ValueError("inconsistent reference partition")
            ref, best = self.reference[j]
            agreement += int((best == prediction).sum())
            y = self.labels[total : total + len(scores)]
            if len(y) != len(scores):
                raise ValueError("too many predictions")
            total += len(y)
            losses.append(-scores.gather(1, y[:, None])[:, 0])
            divergences.append((ref.exp() * (ref - scores)).sum(1))
            predictions.append(prediction)
            if len(self.choices):
                conditional.append(self.choices[scores[:, self.choices].argmax(-1)])
        if total != len(self.labels) or not total:
            raise ValueError("incomplete prediction sequence")
        self.ready = True
        nll = torch.cat(losses)
        kl = torch.cat(divergences)
        if (
            not torch.isfinite(nll).all()
            or not torch.isfinite(kl).all()
            or kl.min() < -1e-9
        ):
            raise FloatingPointError("invalid token loss")
        pred = torch.cat(predictions)
        hit = pred == self.labels
        count = int(hit.sum())
        detail = (0, 0, 0, 0, "", "", "", "")
        if len(self.choices):
            revised = self.previous >= 0
            old = pred == self.previous
            limited = torch.cat(conditional) == self.labels
            detail = (
                int(hit[revised].sum()),
                int(hit[~revised].sum()),
                int(old.sum()),
                int(limited.sum()),
                _bits(revised),
                _bits(hit),
                _bits(old),
                _bits(limited),
            )
        return Score(
            total,
            float(nll.mean()),
            float(kl.mean()),
            float(kl[total // 2 :].mean()),
            count,
            agreement,
            *detail,
        )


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
    *(field.name for field in fields(Score)),
)


class Writer:
    """One file per non-overlapping task range. No input text or labels."""

    def __init__(self, stream, model, task):
        self.model = model
        self.task = task
        self.stream = stream
        self.csv = csv.writer(stream, lineterminator="\n")
        self.csv.writerow(COLUMNS)

    def add(
        self,
        index,
        unit,
        name,
        state,
        common,
        products,
        score,
        *,
        read=0,
        transitions=0,
        comparisons=0,
    ):
        if not all(
            isfinite(x) and x >= 0
            for x in (state, common, products, read, transitions, comparisons)
        ):
            raise ValueError("missing resource count")
        self.csv.writerow(
            [
                self.model,
                self.task,
                index,
                unit,
                name,
                state,
                common,
                products,
                read,
                transitions,
                comparisons,
                *(getattr(score, f.name) for f in fields(Score)),
            ]
        )
        self.stream.flush()
        print(self.model, self.task, index, name, flush=True)
