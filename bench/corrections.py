"""Matched natural continuations and a stratified correction challenge."""

import string
from dataclasses import dataclass

import numpy as np

SEED = 813712


@dataclass(frozen=True)
class Schedule:
    answer: np.ndarray
    previous: np.ndarray
    old_order: np.ndarray
    probes: np.ndarray


@dataclass
class Trial:
    unit: int
    prefix: list[int]
    suffixes: list[list[int]]
    targets: list[int]
    positions: list[int]
    candidates: list[int]
    previous: list[int]


def schedule(unit):
    """Probe one revised and one unchanged key per final-position quartile."""
    rng = np.random.default_rng([SEED, int(unit), 1])
    final = rng.integers(26, size=16)
    changed = np.full(16, -1, dtype=int)
    selected = []
    for start in range(0, 16, 4):
        ids = start + rng.permutation(4)
        changed[ids[:2]] = (final[ids[:2]] + rng.integers(1, 26, size=2)) % 26
        selected.extend((ids[0], ids[2]))
    return Schedule(
        final,
        changed,
        rng.permutation(np.where(changed >= 0)[0]),
        rng.permutation(selected),
    )


def _history(bg, intro, event, plan, n, guard, unit):
    """Keep explicit records outside both protected ends of the prompt."""
    earlier = [event(i, plan.previous[i]) for i in plan.old_order]
    entries = earlier + [event(i, y) for i, y in enumerate(plan.answer)]
    length = n - len(intro) - sum(map(len, entries))
    leading = max(64 - len(intro), 0)
    if len(bg) < length or length < guard + leading + len(entries):
        raise ValueError("records do not fit")
    rng = np.random.default_rng([SEED, int(unit), 2])
    bounds = np.linspace(leading, length - guard, len(entries) + 1, dtype=int)
    cuts = rng.integers(bounds[:-1], bounds[1:])
    ids = intro.copy()
    start = 0
    for pos, entry in zip(cuts, entries, strict=True):
        ids.extend(bg[start:pos])
        ids.extend(entry)
        start = pos
    if len(ids) > n - guard:
        raise ValueError("insufficient separation from final window")
    ids.extend(bg[start:length])
    if len(ids) != n:
        raise ValueError("unexpected prompt length")
    return ids


def _labels_for(plan, choices):
    target = [choices[plan.answer[i]] for i in plan.probes]
    old = [
        choices[plan.previous[i]] if plan.previous[i] >= 0 else -1 for i in plan.probes
    ]
    if len(set(choices)) != 26 or any(a == b for a, b in zip(target, old, strict=True)):
        raise ValueError("ambiguous answer")
    return target, old


def bolt_records(unit, background, tokenizer):
    """Eight independent suffix branches on one global prefix."""
    from .tasks import _chat, _labels

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    intro, after = _chat(
        tokenizer,
        "Look up access letters in the records below. Use the last entry for an ID if it occurs twice. Reply with just the requested uppercase letter.",
    )
    plan = schedule(unit)
    keys = np.random.default_rng([SEED, int(unit), 3]).choice(
        np.arange(10000, 100000), 16, replace=False
    )
    choices = _labels(tokenizer, string.ascii_uppercase)

    def event(i, y):
        return encode(
            f"\nRecord {keys[i]} has access letter {string.ascii_uppercase[y]}.\n"
        )

    prefix = _history(background, intro, event, plan, 2048, 512, unit)
    suffix = [
        encode(f"\nWhat is the access letter for record {keys[i]}?")
        + after
        + encode(f"The access letter for record {keys[i]} is")
        for i in plan.probes
    ]
    if len({len(s) for s in suffix}) != 1:
        raise ValueError("uneven probe lengths")
    target, old = _labels_for(plan, choices)
    return Trial(int(unit), prefix, suffix, target, [], choices, old)


def rwkv_records(unit, background, tokenizer):
    """Eight teacher-forced probes with no repeated key and independent answers."""
    from .ledger import NAMES

    encode = tokenizer.encode
    plan = schedule(unit)
    keys = np.random.default_rng([SEED, int(unit), 4]).choice(
        NAMES.split(), 16, replace=False
    )
    codes = [encode(" " + s) for s in string.ascii_uppercase]
    if any(len(seq) != 1 for seq in codes) or any(
        len(encode(" " + k)) != 1 for k in keys
    ):
        raise ValueError("expected single-token names and choices")
    choices = [y[0] for y in codes]
    intro = [0] + encode(
        "Keep the last code for each name. Later entries replace earlier ones.\n"
    )

    def stem(i):
        return encode(f"\nThe code for {keys[i]} is")

    def event(i, y):
        return stem(i) + codes[y] + encode(".\n")

    prefix = _history(background, intro, event, plan, 512, 96, unit)
    suffix = encode("\nHere are the final codes.\n")
    positions = []
    for i in plan.probes:
        suffix.extend(stem(i))
        positions.append(len(suffix) - 1)
        suffix.extend(codes[plan.answer[i]] + encode(".\n"))
    target, old = _labels_for(plan, choices)
    return Trial(
        int(unit),
        prefix,
        [suffix[: positions[-1] + 1]],
        target,
        positions,
        choices,
        old,
    )


def make(arrays, model, tokenizer, task, index):
    if model not in ("bolt", "rwkv") or task not in ("text", "records"):
        raise ValueError("unexpected model or task")
    unit = int(arrays[task + "_id"][index])
    tokens = arrays[task + "_" + model][index].tolist()
    if task == "records":
        return (bolt_records if model == "bolt" else rwkv_records)(
            unit, tokens, tokenizer
        )
    if model == "bolt":
        ids = [tokenizer.bos_token_id] + tokens[:1088]
        return Trial(unit, ids[:1024], [ids[1024:-1]], ids[1025:], [], [], [])
    return Trial(unit, [], [[0] + tokens[:511]], tokens[:512], [], [], [])
