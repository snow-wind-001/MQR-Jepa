"""Pin public Columbia PushT real recordings for offline prediction only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path(__file__).resolve().parents[1] / ".external/jepa-study/real-pusht"
REPOSITORY = "lerobot/columbia_cairlab_pusht_real"
REVISION = "66482aa15878b5362c98620f7f60ee23ef1d5a2c"
URL = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}"
DATA = "data/chunk-000/file-000.parquet"
EPISODES = "meta/episodes/chunk-000/file-000.parquet"
VIEWS = {key:f"videos/observation.images.{key}/chunk-000/file-000.mp4" for key in ("image","wrist_image")}
FILES = {
    "meta/info.json": (2773,"cf5f9e11f1cf60de22fe9e01aa96e6a6cac915c3de649bf3db75e7a523f810ad"),
    DATA: (992234,"1a26b27431cc0c774abf6be02027c99654f8a01445a6775c52fcdb5d843093ab"),
    EPISODES: (106346,"f593f4090f5b0ce48723c4c5daba47ba4910e51c3b607239d4a952974a58cf4b"),
    "meta/tasks.parquet": (2870,"052d86c25162b5a2c07bdc930a4e69a7fe74182f159e76e6f4232f2f7d8b5c01"),
    VIEWS["image"]: (63765145,"ddd1dcbc502ce2a40137e5c57a2fded6d6dd855cd2e0b47cc35f51c4113db0fe"),
    VIEWS["wrist_image"]: (23647132,"9fbaaf3af705eac9d86d996087276e5c5ef7acaa687f58234405b92768c8da50"),
}


def verify(path: Path, name: str) -> None:
    size, checksum = FILES[name]
    if path.stat().st_size != size or sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("Different file from the pinned recording: "+name)


def obtain(root: Path, name: str, fetch: bool) -> None:
    """Bound transfers to a single file. Only publish after the digest matches."""
    path = root/name
    if path.exists() or not fetch:
        verify(path,name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    size = FILES[name][0]
    tmp = path.with_suffix(path.suffix+".partial")
    for i in range(60):
        ready = tmp.stat().st_size if tmp.exists() else 0
        if ready >= size:
            break
        end = min(ready+6*2**20,size)-1
        result = subprocess.run(["curl","--http1.1","-fsSL","--connect-timeout","20","--max-time","180",
                                 "--range", f"{ready}-{end}", f"{URL}/{name}", "-w","%{http_code}"],
                                stdout=subprocess.PIPE)
        content, status = result.stdout[:-3],result.stdout[-3:]
        if ((status==b"206" and 0 < len(content) <= end-ready+1)
                or (status==b"200" and ready==0 and len(content)==size)):
            with tmp.open("ab") as out:
                out.write(content)
            print(name, ready+len(content), "/", size,flush=True)
        else:
            time.sleep(min(20, 1.5**i))
    verify(tmp,name)
    os.link(tmp,path)
    tmp.unlink()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=BASE)
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--workers",type=int,choices=(1,2,3),default=2)
    args = p.parse_args()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(obtain,args.root,k,args.fetch) for k in FILES]
        for job in jobs:
            job.result()
    info = json.loads((args.root/"meta/info.json").read_text())
    print(REPOSITORY, REVISION, info["total_episodes"], info["total_frames"], info["fps"])


if __name__ == "__main__":
    main()
