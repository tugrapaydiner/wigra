"""Describe exact passage overlap and a lexical baseline for the reading task."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from wigra.rwkv import Trie

from .assets import BOLT, RWKV
from .corpus import articles, books, streams
from .suite import catalog, paper_protocol, protocol
from .tasks import _chat, _labels, squad


def boundaries(data, split):
    """Map the original section indices to headings surrounded by blank rows."""
    rows = pq.read_table(data / "wiki" / f"{split}.parquet", columns=["text"])
    rows = rows.column(0).to_pylist()
    owner = None
    owners = []
    for i, text in enumerate(rows):
        if re.fullmatch(r" = [^=\n]+ = \n?", text):
            if (i == 0 or not rows[i - 1].strip()) and (
                i + 1 == len(rows) or not rows[i + 1].strip()
            ):
                owner = len(owners)
            if owner is None:
                raise ValueError("expected a section heading before any formulas")
            owners.append(owner)
    return owners


def eligibility(data, encode, lengths):
    docs = articles(data, "test")
    owners = boundaries(data, "test")
    merged = {}
    for owner, doc in zip(owners, docs, strict=True):
        merged[owner] = merged.get(owner, "") + doc

    def prefixes(items):
        rows = [(i, encode(doc)) for i, doc in items]
        return {
            n: {i: ids[: n - 1] for i, ids in rows if len(ids) >= n - 1}
            for n in lengths
        }

    original = prefixes(enumerate(docs))
    cleaned = prefixes(merged.items())
    if original != cleaned:
        raise ValueError("different test passages after rejoining formula lines")
    return {n: len(v) for n, v in original.items()}


def usage(data, encode, bos, model, papers=False):
    rwkv = model == "rwkv"
    n = 513 if rwkv else 1089
    sizes = [n] if rwkv else [n, 2049, 4097]
    fit = streams(data, "train", encode, 512 if rwkv else n, 8 if rwkv else 12, bos)
    quota = streams(data, "train", encode, 384, 6, bos, offset=15) if rwkv else []
    owner = boundaries(data, "train")

    def source(indices):
        return {owner[i] for i, _ in indices}

    def grams(ids):
        # Exclude the added start token. Count occurrences in the evaluation split.
        return (tuple(ids[i : i + 16]) for i in range(1, len(ids) - 15))

    ref = {g for _, ids in fit + quota for g in grams(ids)}

    def overlap(docs):
        return sum(g in ref for _, ids in docs for g in grams(ids))

    checks = {
        "fit_passages": len(fit),
        "fit_articles": len(source(fit)),
        "additional_quota_articles": len(source(quota) - source(fit)),
        "test_prefixes_unchanged": eligibility(data, encode, sizes),
        "wiki_shared_16grams": overlap(streams(data, "test", encode, n, bos=bos)),
        "pg_shared_16grams": overlap(books(data, encode, n, bos=bos)),
    }

    if papers:
        from .papers import passages

        selected = list(passages(data, encode, n, bos=bos))
        if [i for i, _ in selected] != paper_protocol()["articles"]:
            raise ValueError("unexpected article selection")
        checks["papers"] = len(selected)
        checks["papers_shared_16grams"] = overlap(selected)
    return checks


def paired_questions(data, tok):
    from .papers import questions

    args = catalog()["paper_qa"]["args"]
    n = args["length"]
    settings = (data, tok, args["split"], n, None, args["seed"])
    intact = questions(*settings, replace=False)
    control = questions(*settings, replace=True)
    yes = _labels(tok, ["Yes"])[0]
    labels = {}
    for a, b in zip(intact, control, strict=True):
        if (
            a.unit != b.unit
            or a.targets != b.targets
            or a.suffixes != b.suffixes
            or len(a.prefix) != n
            or len(b.prefix) != n
            or a.prefix == b.prefix
            or a.prefix[-512:] != b.prefix[-512:]
        ):
            raise ValueError("unpaired reading intervention")
        labels[a.unit] = int(a.targets[0] == yes)
    if list(labels) != paper_protocol()["questions"]:
        raise ValueError("unexpected question selection")
    return {"questions": len(labels), "yes": sum(labels.values())}


def lexical(data, tok):
    """Without using the question, choose uniformly among literal matches."""
    args = protocol()["suites"]["bolt_squad"]["args"]
    suffix = _chat(tok, "")[1] + tok.encode(
        "The correct answer is", add_special_tokens=False
    )
    histogram = Counter()
    score = 0.0
    for ex in squad(data, tok, args["split"], args["length"], None, args["seed"]):
        ids = ex.suffixes[0]
        if ids[-len(suffix) :] != suffix:
            raise ValueError("unexpected question template")
        text = tok.decode(ids[: -len(suffix)])
        choices = re.findall(r"^([ABCD])\. (.+)$", text, re.MULTILINE)
        if [c for c, _ in choices] != list("ABCD"):
            raise ValueError("ambiguous answer options")
        prefix = tok.decode(ex.prefix).casefold()
        hits = [c for c, s in choices if s.strip().casefold() in prefix]
        histogram[len(hits)] += 1
        label = tok.decode(ex.targets).strip()
        score += (label in hits) / len(hits) if hits else 0.25
    return {
        "matching_options": dict(sorted(histogram.items())),
        "expected_accuracy": score / histogram.total(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--papers", action="store_true")
    args = parser.parse_args()
    data = args.data
    tok = AutoTokenizer.from_pretrained(data / BOLT, local_files_only=True)
    trie = Trie(data / RWKV / "tokenizer.json")
    print(
        json.dumps(
            {
                "rwkv": usage(data, trie.encode, 0, "rwkv", args.papers),
                "bolt": usage(
                    data,
                    lambda text: tok.encode(text, add_special_tokens=False),
                    tok.bos_token_id,
                    "bolt",
                    args.papers,
                ),
                "squad": lexical(data, tok),
                **({"paired_qa": paired_questions(data, tok)} if args.papers else {}),
            },
            indent=2,
        )
    )
