"""Prepare pinned E1 checkpoints and official LeWM archives without editing their checkout.

Uses curl and zstd. Existing files are verified but never overwritten. With no
--fetch flag, run entirely offline from downloads/ and meta/ under --home.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
from typing import BinaryIO

BASE = Path(__file__).resolve().parents[1] / ".external/jepa-study"
MODEL_REV = "51a7ad90193c69b8e247a1cf434d90d4a416ae1f"
MODEL_URL = f"https://huggingface.co/INTACT-JEPA/INTACT/resolve/{MODEL_REV}/INTACT"
META = {
    "README.md": "fbd61a2ebb2a85e1af450a824822eabc9d47343bd93d2c49a57d1532bc289bd6",
    "RESULTS.csv": "eb816cba1f051b72c37ee1bafff96a6cf9cb021c6446bf49fbc7eb390ca7e23c",
    "MANIFEST.json": "58b21e6522f7282ae5ba89cb0e3e5e66846e1d094ff9ff8727595047768b41da",
    "AUDITED_RESULTS_20260914.json": "c028de3be74e98792be1e1415662b6c3c133a7373d9104d09e1f7d1b50e60f3a",
}
MODELS = {
    "seed0": "4fc8cd34768ddc431cf0138d8016a1e65330ae1cd5bd060f0846cebe39c0611d",
    "seed42": "b5535232e79e7672832dc824c4b19111c18f4fd43f692f3db49aff0fb562343c",
    "seed3072": "c1aa0f5427e16b553efca69bb9483e688dca0723920f358c0e7080b9ad2fa541",
}
# HF repository suffix, revision, compressed archive, uncompressed dataset, archive SHA-256.
DATA = {
    "tworoom": ("tworooms", "6903a2de048b13819d812da0b4dd661290bc01e4", "tworoom.tar.zst", "tworoom.h5",
                "494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca"),
    "pusht": ("pusht", "655cd446b9929369d7d406001da85c15d1457850", "pusht_expert_train.h5.zst",
              "pusht_expert_train.h5", "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318"),
    "reacher": ("reacher", "e70a080d0d04c6072123c9ebd343acf7fff28dbf", "reacher.tar.zst", "reacher.h5",
                "4ff2385e49712caa89f21b8e0a246e2614b621d3f22cf2d1224d845e879a1cc2"),
    "cube": ("cube", "02a19a67a0dc8c9d6215f89c19e0a597691e152a", "cube_single_expert.tar.zst",
             "ogbench/cube_single_expert.h5", "3725d6a01abd492164441ef0a27e588f52b94a118fab56b96987b1a34a6c2600"),
}
BLOCK = 2 ** 20


def digest(src: BinaryIO, dst: BinaryIO | None = None) -> str:
    h = sha256()
    while buf := src.read(BLOCK):
        h.update(buf)
        if dst is not None:
            dst.write(buf)
    return h.hexdigest()


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as src:
        if digest(src) != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def obtain(url: str, dest: Path, expected: str, fetch: bool) -> None:
    """Only publish after checking the exact revision's checksum."""
    if dest.exists() or not fetch:
        verify(dest, expected)
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(dest.suffix + ".incomplete")
    for _ in range(30):
        result = subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                                 "--continue-at", "-", "--connect-timeout", "30",
                                 "--speed-limit", "8192", "--speed-time", "90", "--output", str(tmp), url])
        if result.returncode == 0:
            break
    verify(tmp, expected)
    os.link(tmp, dest)
    tmp.unlink()


def unpack_weights(home: Path, archive: Path, seed: str) -> dict:
    manifest = json.loads((home / "meta/e1_MANIFEST.json").read_text())
    group = next(g for g in manifest["training_seeds"] if f'seed{g["seed"]}' == seed)
    expected = {r["path"]: r["sha256"] for r in group["shards"]}
    if len(expected) != 4:
        raise ValueError("Expected four separate task weights")
    with tarfile.open(archive, mode="r:gz") as tar:
        members = tar.getmembers()
        if sorted(m.name for m in members) != sorted(expected):
            raise ValueError("Archives must contain exactly the four expected weights")
        for member in members:
            dst = (home / member.name).resolve()
            if not member.isfile() or (home / "checkpoints").resolve() not in dst.parents:
                raise ValueError("Unexpected weight entry")
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=dst.parent) as work:
                    tmp = Path(work) / "weights"
                    with tar.extractfile(member) as source, tmp.open("xb") as out:
                        if digest(source, out) != expected[member.name]:
                            raise ValueError("Wrong released model")
                    os.link(tmp, dst)
            verify(dst, expected[member.name])
    return expected


def unpack_dataset(archive: Path, destination: Path) -> str:
    """Stream one HDF5 file. Do not write paths from an archive to the filesystem."""
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        path = Path(work) / "dataset"
        with subprocess.Popen(["zstd", "-dqc", str(archive)], stdout=subprocess.PIPE) as proc:
            try:
                with path.open("xb") as dst:
                    if archive.name.endswith(".tar.zst"):
                        with tarfile.open(mode="r|", fileobj=proc.stdout) as tf:
                            found = False
                            for info in tf:
                                if info.isfile() and Path(info.name).name == destination.name:
                                    if found:
                                        raise ValueError("Duplicate dataset in archive")
                                    with tf.extractfile(info) as source:
                                        result = digest(source, dst)
                                    found = True
                            if not found:
                                raise ValueError("Missing HDF5 dataset")
                        # Drain optional trailing tar padding before checking zstd's exit status.
                        while proc.stdout.read(BLOCK):
                            pass
                    else:
                        result = digest(proc.stdout, dst)
            except BaseException:
                proc.kill()
                raise
            if proc.wait():
                raise RuntimeError("zstd failed")
        with path.open("rb") as src:
            if src.read(8) != b"\x89HDF\r\n\x1a\n":
                raise ValueError("Invalid HDF5 dataset signature")
        os.link(path, destination)
        return result


def prepare(home: Path, name: str, fetch: bool) -> dict:
    if name in MODELS:
        file = f"intact-goal-e1-single-{name}.tar.gz"
        sig, url = MODELS[name], f"{MODEL_URL}/{file}"
    else:
        repo, rev, file, target, sig = DATA[name]
        url = f"https://huggingface.co/datasets/quentinll/lewm-{repo}/resolve/{rev}/{file}"
    archive = home / "downloads" / file
    obtain(url, archive, sig, fetch)
    receipt = home / "meta" / f"verified-{name}.json"
    if name in MODELS:
        output = unpack_weights(home, archive, name)
    else:
        dst = home / "datasets" / target
        if dst.exists():
            if not receipt.exists():
                raise FileExistsError(f"Unverified dataset already present at {dst}")
            output = json.loads(receipt.read_text())["output"]
            verify(dst, output["datasets/" + target])
        else:
            output = {"datasets/" + target: unpack_dataset(archive, dst)}
    payload = {"url": url, "archive_sha256": sig, "output": output}
    if receipt.exists():
        if payload != json.loads(receipt.read_text()):
            raise ValueError(f"Conflicting verification record in {receipt}")
    else:
        with receipt.open("x") as file_out:
            json.dump(payload, file_out, indent=2, sort_keys=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=BASE)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("assets", nargs="+", choices=[*MODELS, *DATA])
    args = parser.parse_args()
    for name, expected in META.items():
        obtain(f"{MODEL_URL}/{name}", args.home / "meta" / f"e1_{name}", expected, args.fetch)
    for name in args.assets:
        print(name, prepare(args.home, name, args.fetch), flush=True)


if __name__ == "__main__":
    main()
