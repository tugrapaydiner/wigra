"""Deterministic site-grouped evaluation windows from English C4."""

import argparse
import gzip
import hashlib
import ipaddress
import json
import re
import shutil
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np

from .assets import BOLT, RWKV, digest
from .corrections import make

REVISION = "f998d2cd8b92435980789e3ecb2f89b4c68bfe1e"
SHARD = "c4-validation.00000-of-00008.json.gz"
CHECKSUM = "bc35d7c1b1d14b90cd3a394cccbcbe191935edd04bf42ee965379c6e2987a5f0"
TOKEN_DIGEST = "47e137975017114eeec443fd0acda80dbd4985b3e58b800ae897b83471ea9e8d"
TRIAL_DIGEST = "e8284da46ee40d7e39459d99f7a4f63b95f11be6ceaf40e446dc1ee5eb5aed2a"
SIZES = {"text": 192, "records": 128}


def download(data):
    dest = data / "c4" / SHARD
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        url = (
            f"https://huggingface.co/datasets/allenai/c4/resolve/{REVISION}/en/{SHARD}"
        )
        with TemporaryDirectory(dir=dest.parent) as folder:
            tmp = Path(folder) / SHARD
            with urlopen(url, timeout=180) as stream, tmp.open("xb") as out:
                shutil.copyfileobj(stream, out)
            if digest(tmp) != CHECKSUM:
                raise ValueError("C4 download mismatch")
            tmp.replace(dest)
    if digest(dest) != CHECKSUM:
        raise ValueError("unexpected C4 validation shard")
    return dest


def documents(path):
    """This shard contains adjacent JSON objects without line separators."""
    if digest(path) != CHECKSUM:
        raise ValueError("unexpected C4 input")
    decode = json.JSONDecoder().raw_decode
    s = gzip.decompress(path.read_bytes()).decode("utf8")
    begin = 0
    rows = []
    while begin < len(s):
        if s[begin].isspace():
            begin += 1
            continue
        obj, begin = decode(s, begin)
        rows.append((obj["url"], obj["text"]))
    if len(rows) != 45576:
        raise ValueError("incomplete C4 shard")
    return rows


def site(url):
    """Collapse subdomains and multi-label public suffixes conservatively."""
    host = urlsplit(url).hostname
    if not host:
        return None
    host = host.lower().rstrip(".")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        parts = host.split(".")
        if len(parts) >= 2:
            return ".".join(parts[-2:])
    return None


def rank(text):
    return hashlib.sha256(b"rank-allocation/c4/1\0" + text.encode()).digest()


def shingles(text):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())[:2048]
    return {" ".join(words[i : i + 13]) for i in range(len(words) - 12)}


def tokenizers(data):
    from transformers import AutoTokenizer

    from wigra.rwkv import Trie

    tok = AutoTokenizer.from_pretrained(data / BOLT, local_files_only=True)
    rwkv = Trie(data / RWKV / "tokenizer.json")
    return tok, rwkv


def select(data):
    tok, rwkv = tokenizers(data)
    docs = documents(data / "c4" / SHARD)
    order = sorted(range(len(docs)), key=lambda i: rank(str(i)))
    occupied = set()
    known = set()
    windows = {key: [] for key in SIZES}
    for unit in order:
        url, text = docs[unit]
        name = site(url)
        if not name or name in occupied or name in {"wikipedia.org", "wikimedia.org"}:
            continue
        task = "text" if rank(name)[0] < 128 else "records"
        if len(windows[task]) == SIZES[task]:
            continue
        size = 1089 if task == "text" else 2048
        if len(text) < size or len(text) > 65536:
            continue
        tokens = tok.encode(text, add_special_tokens=False)
        if len(tokens) < size or set(tok.all_special_ids).intersection(tokens[:size]):
            continue
        raw = rwkv.encode(text)
        if len(raw) < 512:
            continue
        grams = shingles(text)
        if len(grams) < 128 or 5 * len(known.intersection(grams)) >= len(grams):
            continue
        known.update(grams)
        occupied.add(name)
        windows[task].append((unit, tokens[:size], raw[:512]))
        if len(occupied) == sum(SIZES.values()):
            break
    if len(occupied) != sum(SIZES.values()):
        raise ValueError("too few eligible sites")
    arrays = {}
    for task, rows in windows.items():
        for key, col in zip(
            ("id", "bolt", "rwkv"), zip(*rows, strict=True), strict=True
        ):
            arrays[task + "_" + key] = np.asarray(col, dtype="<i4")
    return arrays


def fingerprint(arrays):
    h = hashlib.sha256()
    for name in sorted(arrays):
        x = arrays[name]
        h.update(name.encode("ascii") + b"\0")
        h.update(np.array(x.shape, dtype="<u8").tobytes())
        h.update(np.ascontiguousarray(x, dtype="<i4").tobytes())
    return h.hexdigest()


def validate(data, arrays):
    """Check both the sample and all model-specific questions and labels."""
    if (
        any(x.dtype != np.dtype("<i4") for x in arrays.values())
        or fingerprint(arrays) != TOKEN_DIGEST
    ):
        raise ValueError("incorrect evaluation population")
    bolt, rwkv = tokenizers(data)
    h = hashlib.sha256()
    for task, count in SIZES.items():
        for index in range(count):
            for name, tok in (("bolt", bolt), ("rwkv", rwkv)):
                trial = make(arrays, name, tok, task, index)
                h.update(
                    json.dumps(
                        vars(trial), sort_keys=True, separators=(",", ":")
                    ).encode()
                )
    if h.hexdigest() != TRIAL_DIGEST:
        raise ValueError("trial construction mismatch")


def load(data, path):
    with np.load(path, allow_pickle=False) as f:
        arrays = dict(f)
    validate(data, arrays)
    return arrays


def prepare(data, path):
    download(data)
    arrays = select(data)
    validate(data, arrays)
    with path.open("xb") as out:
        np.savez(out, **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    if args.verify_only:
        load(args.data, args.out)
    else:
        prepare(args.data, args.out)
    print("tokens", TOKEN_DIGEST)
    print("trials", TRIAL_DIGEST)
