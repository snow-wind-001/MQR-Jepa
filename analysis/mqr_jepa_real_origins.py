"""Match the two logged LeRobot channels to the original Columbia RLDS fields by value."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_real_pusht as real
from experiments import mqr_jepa_real_pusht_assets as assets
from experiments.mqr_jepa_pusht_arrivals import save

BASE = "https://storage.googleapis.com/gresearch/robotics/columbia_cairlab_pusht_real/0.1.0/"
META = {"features.json": "ef8b62bdb14d8dbf4e1f9ad48df4889dcd8954b6a0225399fc60aab620807b0d",
        "dataset_info.json": "3416e656e6c921705a512c5001772c92c2c574462d4e47364d7978d5e5b672af"}
CACHE = real.e1.DEFAULT_HOME/"meta/real-pusht"
OUTPUT = real.DEFAULT_RESULTS/"origin_map.json"
FIELDS = {"steps/action/world_vector": 3, "steps/observation/robot_state": 2}


def fetch(name: str, path: Path, offset: int | None) -> None:
    """Fetch a small header segment from a public record. Large encoded image fields are skipped."""
    command = ["curl", "--http1.1", "-fsSL", "--connect-timeout", "12", "--max-time", "45",
               "--retry", "8", "--retry-all-errors", "--retry-delay", "2", "--max-filesize", "65536"]
    if offset is not None:
        command += ["--range", f"{offset}-{offset+32767}"]
    raw = subprocess.check_output([*command, BASE+name])
    check(0 < len(raw) <= 32768, "Expected a small metadata response")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)


def varint(data: bytes, position: int) -> tuple[int, int]:
    """Read a length in the public Protocol Buffers encoding."""
    n = 0
    for j in range(10):
        value = data[position]
        position += 1
        n |= (value & 127) << (7*j)
        if value < 128:
            return n, position
    raise ValueError("Invalid length")


def field(data: bytes, pos: int, tag: int) -> tuple[int, int]:
    check(data[pos] == tag, "Different TF Example schema")
    return varint(data, pos+1)


class Shard:
    def __init__(self, name: str, download: bool):
        self.name = name
        self.download = download
        self.begin, self.raw = 0, b""
        self.hashes = {}

    def segment(self, offset: int) -> bytes:
        if self.begin <= offset < self.begin+len(self.raw)-8192:
            return self.raw[offset-self.begin:]
        file = CACHE/"rlds-fields"/self.name/str(offset)
        if self.download and not file.exists():
            fetch(self.name, file, offset)
        self.raw, self.begin = file.read_bytes(), offset
        self.hashes[str(offset)] = real.e1.sha256_file(file)
        return self.raw

    def example(self, offset: int) -> tuple[dict, int]:
        """Read a TFRecord Example map with length-delimited float lists. No code is deserialized."""
        buf = self.segment(offset)
        size = int.from_bytes(buf[:8], "little")
        check(0 < size < 1_000_000_000, "Invalid example size")
        count, header = field(buf, 12, 10)
        end = offset+12+size
        check(count+header+offset == end, "Incorrect features boundary")
        pos, found = offset+header, {}
        while pos < end:
            buf = self.segment(pos)
            size, origin = field(buf, 0, 10)
            width, start = field(buf, origin, 10)
            name = buf[start:start+width].decode()
            if name in FIELDS:
                i = start+width
                for tag in (18, 18, 10):
                    n, i = field(buf, i, tag)
                check(i+n == origin+size and n % (4*FIELDS[name]) == 0 and i+n <= len(buf)
                      and name not in found, "Invalid packed float array")
                found[name] = np.frombuffer(buf[i:i+n], dtype="<f4").reshape(-1, FIELDS[name])
            pos += origin+size
            if len(found) == 2:
                break
        check(set(found) == set(FIELDS) and pos <= end, "Missing vector fields")
        return found, end+4


def original_rows(item: tuple) -> tuple:
    split, shard, total, n, download = item
    file = Shard(f"columbia_cairlab_pusht_real-{split}.tfrecord-{shard:05}-of-{total:05}", download)
    pos, rows = 0, []
    for number in range(n):
        record, pos = file.example(pos)
        a, s = record["steps/action/world_vector"], record["steps/observation/robot_state"]
        check(len(a) == len(s) and not a[:, 2].any(), "Unexpected nonplanar actions")
        rows.append(dict(split=split, shard=shard, ordinal=number, length=len(a),
                         world=digest(a), state=digest(s)))
    return file.name, file.hashes, rows


def main(download: bool, verify: bool) -> None:
    import pyarrow.parquet as pq

    root = real.e1.DEFAULT_HOME/"real-pusht"
    assets.verify(root/assets.DATA, assets.DATA)
    for name, sha in META.items():
        if download and not (CACHE/name).exists():
            fetch(name, CACHE/name, None)
        check(real.e1.sha256_file(CACHE/name) == sha, "Public metadata changed")
    info = read(CACHE/"dataset_info.json")
    check(info["description"] == "UR5 planar pushing tasks" and info["version"] == "0.1.0", "Source drift")
    tasks = [(k["name"], i, len(k["shardLengths"]), int(n), download)
             for k in info["splits"] for i, n in enumerate(k["shardLengths"])]
    tab = pq.read_table(root/assets.DATA, columns=["episode_index", "action", "observation.state"])
    ep = tab["episode_index"].to_numpy()
    a = np.asarray(tab["action"].to_pylist(), dtype=np.float32)
    s = np.asarray(tab["observation.state"].to_pylist(), dtype=np.float32)
    check(a.shape == (27808, 7) and s.shape == (27808, 8) and not (a[:, 2:].any() or s[:, 2:].any()),
          "Unexplained additional data")
    local = {(digest(a[ep == i, :3]), digest(s[ep == i, :2])): i for i in range(136)}
    check(len(local) == 136, "Repeated records")
    hashes, rows = {}, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, parts, examples in pool.map(original_rows, tasks):
            hashes[name] = parts
            for row in examples:
                key = row["world"], row["state"]
                check(key in local, f"Different recorded values in {name} example {row['ordinal']}")
                index = local.pop(key)
                group = next(k for k, (lo, hi) in real.SPLITS.items() if lo <= index < hi)
                rows.append(dict(local=index, local_split=group, **row))
            print("Matched", name, len(rows), flush=True)
    check(len(rows) == 136 and not local and sum(x["length"] for x in rows) == len(a), "Lost episodes")
    groups = {k: {t: sorted(r["local"] for r in rows if r["split"] == k and r["local_split"] == t)
                  for t in real.SPLITS} for k in ("train", "test")}
    check(sum(len(v) for v in groups["test"].values()) == 14, "Wrong source test size")
    save(OUTPUT, dict(code=real.e1.sha256_file(Path(__file__)), metadata=META, url=BASE, files=hashes,
                      local=assets.FILES[assets.DATA][1], episodes=rows, groups=groups), verify)
    print("Checked real origins", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    main(args.fetch, args.verify)
