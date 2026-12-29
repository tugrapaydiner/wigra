"""Compare a fresh run of all five primary quality workloads with the release."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .assets import digest
from .evidence import export, read, require
from .suite import PROTOCOL, protocol, run


def compare_table(raw, reference, normalized, name, expected):
    file = name + ".csv"
    require(digest(reference / file) == expected, f"{name} reference digest")
    require(not (raw / file).samefile(reference / file), f"{name} needs a separate run")
    observed = read(raw, name)
    released = read(reference, name)
    require(observed.keys() == released.keys(), f"{name} pairing")
    for key, row in observed.items():
        if row != released[key]:
            fields = [k for k, v in row.items() if v != released[key][k]]
            raise ValueError(f"{name} differs at {key} in {', '.join(fields)}")
    export(observed, normalized, name)
    require(digest(normalized / file) == expected, f"{name} normalized digest")
    return len(observed)


def reproduce(raw, reference, data=None):
    manifest = json.loads((reference / "manifest.json").read_text())
    require(digest(PROTOCOL) == manifest["protocol"], "different study protocol")
    names = list(protocol()["primary"])
    if data is not None:
        require(not raw.exists(), "use a new output directory for inference")
        run(data, raw, names, show=False)
    total = 0
    with TemporaryDirectory() as folder:
        for name in names:
            expected = manifest["evidence"][name + ".csv"]
            rows = compare_table(raw, reference, Path(folder), name, expected)
            print(name, rows, expected, flush=True)
            total += rows
    print(f"Matched {total:,} rows across {len(names)} primary quality tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="directory of fresh measurements")
    parser.add_argument("--reference", type=Path, default=Path("results"))
    parser.add_argument("--run", type=Path, metavar="DATA", help="run inference first")
    args = parser.parse_args()
    reproduce(args.raw, args.reference, args.run)
