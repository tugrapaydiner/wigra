"""Paired scientific paper passages and support interventions from QASPER."""

import numpy as np
import pyarrow.parquet as pq

from .tasks import Example, _chat, _labels


def paragraphs(row):
    return [
        p.strip()
        for group in row["full_text"]["paragraphs"]
        for p in group
        if p.strip()
    ]


def articles(data, split):
    if split not in ("test", "validation"):
        raise ValueError("expected a QASPER evaluation split")
    data = pq.read_table(data / "papers" / (split + ".parquet"))
    if len(set(data["id"].to_pylist())) != len(data):
        raise ValueError("duplicate QASPER paper")
    return enumerate(data.to_pylist())


def passages(data, encode, length, count=None, bos=0, split="test"):
    """Use a tokenizer-independent length filter for both text models."""
    seen = 0
    for idx, row in articles(data, split):
        text = "\n\n".join(paragraphs(row))[:8192]
        if len(text) < 8192:
            continue
        ids = [bos] + encode(text)
        if len(ids) < length:
            raise ValueError(f"short tokenization of paper {idx}")
        yield idx, ids[:length]
        seen += 1
        if count and seen == count:
            return
    if count and seen < count:
        raise ValueError("insufficient papers")


def language(data, tok, split, n, count, tail):
    for idx, ids in passages(
        data,
        lambda s: tok.encode(s, add_special_tokens=False),
        n + tail + 1,
        count,
        tok.bos_token_id,
        split,
    ):
        yield Example(idx, ids[:n], [ids[n:-1]], ids[n + 1 :], [])


def consensus(row, body):
    """Only unanimous binary labels with full, traceable textual support."""
    qa = row["qas"]
    for prompt, votes in zip(qa["question"], qa["answers"], strict=True):
        if len(set(votes["worker_id"])) < 2:
            continue
        decisions = votes["answer"]
        labels = {a["yes_no"] for a in decisions}
        if (
            len(labels) != 1
            or None in labels
            or any(a["unanswerable"] or not a["evidence"] for a in decisions)
        ):
            continue
        evidence = {s.strip() for a in decisions for s in a["evidence"]}
        if not evidence or not evidence.issubset(body):
            continue
        support = dict.fromkeys(p for p in body if p in evidence)
        background = [p for p in body if p not in evidence]
        yield prompt, labels.pop(), "\n\n".join(support), "\n\n".join(background)


def questions(data, tok, split, n, count, seed, replace):
    """One paired intervention per eligible paper, outside the local window."""

    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    before, after = _chat(
        tok,
        "Read these excerpts from a scientific paper. Answer the question with Yes or No.",
    )
    sep = enc("\n\n")
    options = _labels(tok, ("No", "Yes"))
    seen = 0
    for idx, row in articles(data, split):
        for prompt, label, evidence, rest in consensus(row, paragraphs(row)):
            block = enc(evidence)
            free = n - len(before) - 2 * len(sep) - len(block)
            if len(block) > 768 or len(enc(prompt)) > 96 or free < 512:
                continue
            context = enc(rest)
            if len(context) < free + len(block):
                continue
            pos = np.random.default_rng([seed, idx]).integers(free - 512 + 1)
            if replace:
                block = context[free : free + len(block)]
            prefix = before + context[:pos] + sep + block + sep + context[pos:free]
            suffix = enc("\nQuestion: " + prompt) + after + enc("The answer is")
            yield Example(idx, prefix, [suffix], [options[int(label)]], sorted(options))
            seen += 1
            break
        if count and seen == count:
            return
    if count and seen < count:
        raise ValueError("insufficient QASPER questions")
