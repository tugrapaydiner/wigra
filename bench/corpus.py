"""One independent unit per WikiText article."""

import re
from pathlib import Path

import pyarrow.parquet as pq


def articles(root, split):
    rows = pq.read_table(Path(root) / "wiki" / f"{split}.parquet", columns=["text"])
    docs = []
    for row in rows.column("text").to_pylist():
        if re.fullmatch(r" = [^=\n]+ = \n?", row):
            docs.append([])
        if docs:
            docs[-1].append(row)
    return ["".join(doc) for doc in docs]


def streams(root, split, encode, length, count=None, bos=0, offset=0):
    result = []
    for index, doc in enumerate(articles(root, split)):
        if index < offset:
            continue
        ids = [bos] + encode(doc)
        if len(ids) >= length:
            result.append((index, ids[:length]))
        if count and len(result) == count:
            break
    if count and len(result) < count:
        raise ValueError("insufficient independent articles")
    return result
