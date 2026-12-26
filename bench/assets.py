"""Download and verify the public checkpoints and dataset used for evaluation."""

import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

RWKV = "RWKV7-G1n-1.5B-20261212"
BOLT = "NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"

# component, path on Hugging Face, immutable revision, destination and digests
ASSETS = {
    "bolt": (
        "nvidia/" + BOLT,
        "a72c56a64fbff24246ca8ffb44e7e445c1d08631",
        BOLT,
        {
            "config.json": "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330",
            "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
            "tokenizer_config.json": "c18e76268a8eaaf3a0014531eeb294f7651272bc89a3941e7577af130b3ad7ee",
            "generation_config.json": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
            "chat_template.jinja": "eb6e372b1e1dbdb3782d3c264a292afb446df162d3afaed6a8d7052c570fb571",
            "model.safetensors.index.json": "bc84db17cfc8dd767f01d86229dc5d6855eb0607fc1dd01a546b236888363e26",
            "model-frozen-shared-kv.safetensors": "d2bc44c8d46c59de46f8a6c8ecd1db734a7292e812e14cd066b478352b52148e",
            "model-00001-of-00001.safetensors": "c6781838e60447855dd8e56f5de8f887d7a574c1ed411b91a59306481f7c1ee9",
        },
    ),
    "rwkv": (
        "RWKV/" + RWKV,
        "a9b1895d8696a51c1b7978776c66930a6a3f709f",
        RWKV,
        {
            "config.json": "8688023f3a2389852b1048fc461e978e7fedc8b1202b7eb8788274cbee9532b9",
            "tokenizer.json": "2a0e5b9fc90098eaa992bb725a58ef085d102707a26b58f6cf722d8ebeb6fa67",
            "model.safetensors.index.json": "f619397516f2d8e1fc2a63a476533c329a6d72cba3c71af0aecf39154f0831ac",
            "model-00001-of-00003.safetensors": "bab84b886980915fd028bbc3e42b49b06d0f582e1ae81b16a6a28a6f064b527b",
            "model-00002-of-00003.safetensors": "14f5596ea1273cd3d2338e37959034de2926b090a6db30aed0b55d8952aead78",
            "model-00003-of-00003.safetensors": "6343bcd52c459df109c61be767a90beb2ce42d76ed8e3e822cd709b7e27d28e0",
        },
    ),
    "papers": (
        "datasets/allenai/qasper",
        "06806e4608976fc2fac0a090ac425d5b2b29caf4",
        "papers",
        {
            "test.parquet": "206d05a86672dc330a47de4ff95eb0042d5ce0c74a84885bc3d15c36ae67b86e",
            "validation.parquet": "089781b91c337d348dd9e8b57cc8adc100ed2d9cab84a6127402bcccf1559222",
        },
    ),
    "pg": (
        "datasets/emozilla/pg19-test",
        "c5e39bf32e33f9111323aa68d7d9000d22722035",
        "pg",
        {
            "test.parquet": "9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc",
        },
    ),
    "squad": (
        "datasets/rajpurkar/squad",
        "7b6d24c440a36b6815f21b70d25016731768db1f",
        "squad",
        {
            "train.parquet": "ea7f52bac024f6b1bdc7aaa2a4ee302cba8c2fdc8d4a235cf18a9a5196b6175b",
            "validation.parquet": "8c6646d36bd5a95061e076788cf3161d11f6f3e7d625dac7a83bbed0a49f69f7",
        },
    ),
    "wiki": (
        "datasets/Salesforce/wikitext",
        "b08601e04326c79dfdd32d625aee71d232d685c3",
        "wiki",
        {
            "train.parquet": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
            "validation.parquet": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
            "test.parquet": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
        },
    ),
}


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def prepare(root, component, verify_only):
    repo, sha, name, files = ASSETS[component]
    dest = root / name
    dest.mkdir(parents=True, exist_ok=True)
    for file, expected in files.items():
        target = dest / file
        if not target.exists() and not verify_only:
            source = file
            if component == "wiki":
                source = "wikitext-2-raw-v1/" + file.replace(
                    ".parquet", "-00000-of-00001.parquet"
                )
            if component == "papers":
                source = f"qasper/{target.stem}/0000.parquet"
            if component == "pg":
                source = "data/test-00000-of-00001-29a571947c0b5ccc.parquet"
            if component == "squad":
                source = "plain_text/" + file.replace(
                    ".parquet", "-00000-of-00001.parquet"
                )
            url = f"https://huggingface.co/{repo}/resolve/{sha}/{source}"
            tmp = target.with_suffix(target.suffix + ".part")
            with urlopen(url, timeout=180) as stream, tmp.open("wb") as out:
                shutil.copyfileobj(stream, out, length=1024 * 1024)
            if digest(tmp) != expected:
                raise ValueError(f"checksum mismatch in {tmp}")
            tmp.replace(target)
        elif digest(target) != expected:
            raise ValueError(f"checksum mismatch in {target}")
        print("verified", target, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("components", nargs="+", choices=list(ASSETS))
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    for item in args.components:
        prepare(args.data, item, args.verify_only)
