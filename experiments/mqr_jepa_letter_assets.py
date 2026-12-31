"""Verify the public 11M-ACT letters scene. Download only on explicit --fetch."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/".external/jepa-study/letters/act-8533bf3"
MANIFEST = Path(__file__).with_suffix(".json")


def verify(folder: Path = DEFAULT, fetch: bool = False) -> Path:
    """Check the pinned MJCF, PiPER meshes, simulation helper and evaluation cases."""
    info = json.loads(MANIFEST.read_text())
    base = f"https://raw.githubusercontent.com/{info['repo']}/{info['revision']}/"
    for name, expected in info["files"].items():
        p = folder/name
        if not p.resolve().is_relative_to(folder.resolve()):
            raise ValueError(name)
        if not p.is_file():
            if not fetch:
                raise FileNotFoundError(f"{p} missing. Run experiments/mqr_jepa_letter_assets.py --fetch")
            with urlopen(base+name, timeout=150) as response:
                data = response.read()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected contents at {base+name}")
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as stream:
                stream.write(data)
        if sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed file, refusing to overwrite {p}")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--assets", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(verify(args.assets, args.fetch)/"sim/jepa.xml")
