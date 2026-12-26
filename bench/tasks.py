"""Prompt/continuation splits. No question or label enters the KV policy."""

import string
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from .corpus import books, streams


@dataclass
class Example:
    unit: int
    prefix: list[int]
    suffixes: list[list[int]]
    targets: list[int]
    candidates: list[int]


def _chat(tok, instruction):
    marker = "MEMORY_INSERTION_POINT"
    text = tok.apply_chat_template(
        [{"role": "user", "content": instruction + "\n" + marker + "\n"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = text.split(marker)
    return tok.encode(before, add_special_tokens=False), tok.encode(
        after, add_special_tokens=False
    )


def _labels(tok, alphabet):
    options = [tok.encode(" " + c, add_special_tokens=False) for c in alphabet]
    if any(len(opt) != 1 for opt in options):
        raise ValueError("each possible answer must be one token")
    return [s[0] for s in options]


def _insert(base, parts, n, rng, *, guard=0):
    """Place each complete record within a distinct stratum of the background."""
    remaining = n - sum(map(len, parts))
    if guard < 0 or len(base) < remaining or remaining - guard < len(parts):
        raise ValueError("invalid prompt length")
    edges = np.linspace(0, remaining - guard, len(parts) + 1, dtype=int)
    cuts = rng.integers(edges[:-1], edges[1:])
    result = []
    start = 0
    for pos, part in zip(cuts, parts, strict=True):
        result.extend(base[start:pos])
        result.extend(part)
        start = pos
    result.extend(base[start:remaining])
    return result


def wiki(data, tok, split, n, count, tail):
    for idx, ids in streams(
        data,
        split,
        lambda s: tok.encode(s, add_special_tokens=False),
        n + tail + 1,
        count,
        bos=tok.bos_token_id,
    ):
        # The first target after prefill is predicted without a compressed read.
        yield Example(idx, ids[:n], [ids[n:-1]], ids[n + 1 :], [])


def pg(data, tok, n, count, tail):
    for idx, ids in books(
        data,
        lambda s: tok.encode(s, add_special_tokens=False),
        n + tail + 1,
        count,
        bos=tok.bos_token_id,
    ):
        yield Example(idx, ids[:n], [ids[n:-1]], ids[n + 1 :], [])


def records(data, tok, split, n, count, seed, overwrite=False):
    """Four probe branches, one for each quartile of the final records."""
    if overwrite and n < 2048:
        raise ValueError("overwrite requires at least 2048 tokens")

    def enc(x):
        return tok.encode(x, add_special_tokens=False)

    before, after = _chat(
        tok,
        "Look up access letters in the records below. Use the last entry for an ID if it occurs twice. Reply with just the requested uppercase letter.",
    )
    alphabet = string.ascii_uppercase
    choices = _labels(tok, alphabet)
    for idx, ids in streams(data, split, enc, n + 1, count, bos=tok.bos_token_id):
        rng = np.random.default_rng([seed, idx])
        numbers = rng.choice(np.arange(10000, 100000), size=16, replace=False)
        values = rng.integers(0, len(choices), size=16)
        selected = np.arange(0, 16, 4) + rng.integers(0, 4, size=4)

        def record(i, letter, numbers=numbers):
            return enc(f"\nRecord {numbers[i]} has access letter {alphabet[letter]}.\n")

        parts = [record(i, v) for i, v in enumerate(values)]
        if overwrite:
            # All earlier values differ from their final replacements.
            parts = [
                record(i, (v + rng.integers(1, len(choices))) % len(choices))
                for i, v in enumerate(values)
            ] + parts
        # The last 512 tokens contain background only. The local cache
        # therefore cannot contain any explicit key or answer record.
        prefix = before + _insert(ids[1:], parts, n - len(before), rng, guard=512)
        suffixes = [
            enc(f"\nWhat is the access letter for record {numbers[i]}?")
            + after
            + enc(f"The access letter for record {numbers[i]} is")
            for i in selected
        ]
        targets = [choices[values[i]] for i in selected]
        yield Example(idx, prefix, suffixes, targets, choices)


def squad(data, tok, split, n, count, seed):
    """A derived four-way reading task. Cluster by article title."""

    def enc(x):
        return tok.encode(x, add_special_tokens=False)

    before, after = _chat(
        tok,
        "Use the passages to answer the multiple-choice question. Respond with the letter of the correct choice.",
    )
    labels = _labels(tok, "ABCD")
    titles = defaultdict(list)
    corpus = pq.read_table(
        data / "squad" / ("validation.parquet" if split == "test" else "train.parquet")
    )
    for row in corpus.to_pylist():
        titles[row["title"]].append(row)
    names = sorted(titles)
    if count and count > len(names):
        raise ValueError("not enough SQuAD titles")
    for idx, title in enumerate(names[:count]):
        rng = np.random.default_rng([seed, idx])
        items = titles[title]
        valid = [
            r
            for r in items
            if len(enc(r["context"])) < n // 3
            and len(enc(r["question"])) <= 48
            and len(enc(r["answers"]["text"][0])) <= 12
        ]
        if not valid:
            raise ValueError(f"no eligible question for {title}")
        r = valid[rng.integers(len(valid))]
        gold = r["answers"]["text"][0]
        correct = {s.strip().casefold() for s in r["answers"]["text"]}
        distractors = sorted(
            {
                e["answers"]["text"][0]
                for e in items
                if e["answers"]["text"][0].strip().casefold() not in correct
                and len(e["answers"]["text"][0]) < 60
            }
        )
        if len(distractors) < 3:
            raise ValueError(f"insufficient distractors for {title}")
        options = list(rng.choice(distractors, size=3, replace=False))
        answer = int(rng.integers(4))
        options.insert(answer, gold)
        background = []
        while len(background) < n:
            other = names[rng.integers(len(names))]
            if other == title:
                continue
            candidates = titles[other]
            background += enc(
                candidates[rng.integers(len(candidates))]["context"] + "\n\n"
            )
        passage = enc("\n\n" + r["context"] + "\n\n")
        prefix = before + _insert(
            background, [passage], n - len(before), rng, guard=512
        )
        question = (
            "\nQuestion: "
            + r["question"]
            + "\n"
            + "\n".join(f"{l}. {o}" for l, o in zip("ABCD", options, strict=True))
        )
        suffix = enc(question) + after + enc("The correct answer is")
        yield Example(idx, prefix, [suffix], [labels[answer]], labels)
