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


def books(root, encode, length, count=None, bos=0):
    """One passage per PG-19 test book, in a fixed random order."""
    import numpy as np

    data = pq.read_table(Path(root) / "pg/test.parquet", columns=["url", "text"])
    if data.num_rows != 100 or len(set(data["url"].to_pylist())) != 100:
        raise ValueError("expected 100 distinct PG-19 books")
    order = np.random.default_rng(38172).permutation(data.num_rows)
    result = []
    for idx in order:
        text = data["text"][int(idx)].as_py()
        start = text.find(" ", len(text) // 3) + 1
        ids = [bos] + encode(text[start : start + 16 * length])
        if len(ids) < length:
            continue
        result.append((int(idx), ids[:length]))
        if count and len(result) == count:
            break
    if count and len(result) < count:
        raise ValueError("insufficient eligible PG-19 books")
    return result
