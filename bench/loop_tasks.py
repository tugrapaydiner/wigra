"""Paired natural text and two-hop lookups for the Bolt depth experiment."""

import string
from dataclasses import dataclass

import numpy as np

from .papers import articles, paragraphs
from .tasks import _chat, _insert, _labels

LENGTH = 1024
TAIL = 32
SEED = 411907


@dataclass
class Sample:
    unit: int
    prompt: list
    suffix: list
    targets: list
    choices: list
    obsolete: list


def ledger(unit, ids, tok):
    """Four single and four overwritten pairs. Both queries use the same label."""

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    before, after = _chat(
        tok,
        "Each file is assigned to a bin. Each bin has a letter. "
        "For a file, find its bin and then look up that bin's letter. "
        "Always use the last letter assigned to the bin. "
        "Reply with just the requested uppercase letter.",
    )
    choices = _labels(tok, string.ascii_uppercase)
    rng = np.random.default_rng([SEED, unit])
    files, bins = rng.choice(np.arange(10000, 100000), (2, 8), replace=False)
    labels = rng.choice(list(string.ascii_uppercase), 12, replace=False)
    # The first four bins are updated. Independently shuffle both maps
    # and the corrections to avoid an ordinal shortcut.
    first = [*labels[8:], *labels[4:8]]
    links = [
        encode(f"\nFile {files[i]} is in bin {bins[i]}.\n") for i in rng.permutation(8)
    ]
    initial = [
        encode(f"\nBin {bins[i]} has letter {first[i]}.\n") for i in rng.permutation(8)
    ]
    changes = [
        encode(f"\nBin {bins[i]} has letter {labels[i]}.\n") for i in rng.permutation(4)
    ]
    prompt = before + _insert(
        ids[1:], links + initial + changes, LENGTH - len(before), rng, guard=512
    )
    suffix = [
        encode(f"\nWhat is the current letter for {kind} {number}?")
        + after
        + encode("The letter is")
        for kind, keys in (("bin", bins), ("file", files))
        for number in keys
    ]
    if len(prompt) != LENGTH or len(set(map(len, suffix))) != 1:
        raise ValueError("inconsistent lookup lengths")

    def index(letter):
        return string.ascii_uppercase.index(letter)

    return Sample(
        unit,
        prompt,
        suffix,
        [index(t) for t in labels[:8]] * 2,
        choices,
        [index(t) for t in labels[8:]] + [-1] * 4,
    )


def samples(data, tokenizer, units, task):
    if task not in ("text", "ledger") or len(units) != len(set(units)):
        raise ValueError("invalid evaluation request")
    source = dict(articles(data, "validation"))
    for i in units:
        text = "\n\n".join(paragraphs(source[i]))[:8192]
        ids = [tokenizer.bos_token_id] + tokenizer.encode(
            text, add_special_tokens=False
        )
        if len(text) != 8192 or len(ids) < LENGTH + TAIL + 1:
            raise ValueError("insufficient paper context")
        if task == "ledger":
            yield ledger(i, ids, tokenizer)
        else:
            yield Sample(
                i,
                ids[:LENGTH],
                [ids[LENGTH : LENGTH + TAIL]],
                ids[LENGTH + 1 : LENGTH + TAIL + 1],
                [],
                [],
            )


def audit(data):
    """Check split identity and exact lexical overlap of natural passages."""
    from transformers import AutoTokenizer

    from .assets import BOLT
    from .corpus import streams
    from .loop_cost import units
    from .papers import passages

    tok = AutoTokenizer.from_pretrained(data / BOLT, local_files_only=True)

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    def grams(ids):
        # Omit the start token and count overlapping 16-token windows.
        for i in range(1, len(ids) - 15):
            yield tuple(ids[i : i + 16])

    pool = [
        i
        for i, row in articles(data, "validation")
        if i >= 64 and len("\n\n".join(paragraphs(row))) >= 8192
    ]
    chosen = units()
    if sorted(np.random.default_rng(SEED).permutation(pool)[: len(chosen)]) != chosen:
        raise ValueError("different eligible papers")
    previous = {row["id"] for _, row in articles(data, "test")}
    current = {row["id"] for i, row in articles(data, "validation") if i in chosen}
    if previous.intersection(current) or len(current) != len(chosen):
        raise ValueError("duplicate papers across evaluation sets")

    windows = {}
    for ex in samples(data, tok, chosen, "text"):
        windows[ex.unit] = list(grams(ex.prompt + ex.suffix[0] + ex.targets[-1:]))
    vocabulary = set().union(*windows.values())

    def intersect(docs):
        seen = set()
        for _, ids in docs:
            seen.update(g for g in grams(ids) if g in vocabulary)
        return seen

    bos = tok.bos_token_id
    train = intersect(streams(data, "train", encode, 1089, 12, bos=bos))
    prior = intersect(passages(data, encode, 1089, bos=bos))
    count = [sum(g in prior for g in row) for row in windows.values()]
    target = [sum(g in prior for g in row[-TAIL:]) for row in windows.values()]
    return {
        "eligible": len(pool),
        "papers": len(current),
        "shared_paper_ids": len(previous & current),
        "windows": sum(map(len, windows.values())),
        "wiki_train_overlap": sum(g in train for row in windows.values() for g in row),
        "papers_test_overlap": sum(count),
        "papers_with_overlap": sum(x > 0 for x in count),
        "max_per_paper": max(count),
        "target_overlap": sum(target),
        "target_overlap_papers": [i for i, n in zip(chosen, target, strict=True) if n],
    }
