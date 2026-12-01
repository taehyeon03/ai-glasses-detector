"""Fetch the team's research dataset and two official pretrained checkpoints."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

DATASET = "KTH03/camera-glasses-research-20261127"
MODELS = {
    "yoloe-26n-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26n-seg.pt",
        "1741c1f8da3cea47e2c01829c334a50dc0b9bbd05e685b90a3ce84fae32c8c1b",
    ),
    "mobileclip_s0.pt": (
        "https://huggingface.co/apple/MobileCLIP-S0/resolve/main/mobileclip_s0.pt",
        "809b408eff74f8058843e86a1f92967097d42ba782450e85b8f4867b7f0ca0b7",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_model(directory, name):
    url, expected = MODELS[name]
    target = directory / name
    if target.is_file() and sha256(target) == expected:
        return target
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as out:
        partial = Path(out.name)
    try:
        with urlopen(url, timeout=60) as source, partial.open("wb") as out:
            shutil.copyfileobj(source, out)
        if sha256(partial) != expected:
            raise ValueError("checkpoint SHA-256 mismatch")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def fetch_data(directory):
    from huggingface_hub import HfApi, get_token, snapshot_download

    token = get_token()
    if not token:
        raise RuntimeError("Accept the dataset access terms and sign in to Hugging Face locally.")
    revision = HfApi().dataset_info(DATASET, token=token).sha
    target = directory / revision
    snapshot_download(DATASET, repo_type="dataset", revision=revision, token=token,
                      local_dir=target, max_workers=2)
    entries = (target / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if not entries:
        raise ValueError("empty SHA256SUMS")
    for entry in entries:
        expected, name = entry.split(maxsplit=1)
        path = (target / name.lstrip("*")).resolve()
        if target.resolve() not in path.parents or sha256(path) != expected.lower():
            raise ValueError("dataset checksum failed: " + name)
    print(json.dumps({"dataset": DATASET, "revision": revision, "files_verified": len(entries)}))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--only", choices=["models", "dataset"])
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    errors = []
    if args.only != "dataset":
        for name in MODELS:
            try:
                print(fetch_model(root / "models", name), flush=True)
            except (OSError, ValueError) as exc:
                errors.append(f"{name}: {exc}")
    if args.only != "models":
        try:
            print(fetch_data(root / "datasets"), flush=True)
        except Exception as exc:
            errors.append(f"{DATASET}: {exc}")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
