"""Prepare the letter cutaways from the verified 25 fps letter studio cache."""
from pathlib import Path
import argparse
import subprocess

import cv2
import numpy as np


def stitch(cache: Path, dest: Path) -> None:
    cv2.setNumThreads(1)
    dest.mkdir(exist_ok=True, parents=True)
    for kind, n in (("grid", 725), ("letters", 725), ("detail", 340)):
        pipe = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-s", "1280x720", "-r", "25", "-i", "-", "-an", "-vcodec", "libx264",
            "-threads", "6", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p",
            str(dest/f"{kind}.mp4")], stdin=subprocess.PIPE)
        for i in range(n):
            if kind == "grid":
                out = np.full((720,1280,3), 20, np.uint8)
                for k in range(9):
                    x, y = 427*(k%3), 240*(k//3)
                    img = cv2.imread(str(cache/f"camera_{k}"/f"{i:04d}.jpg"))
                    out[y:y+238, x:x+425] = cv2.resize(img, (425,238), interpolation=cv2.INTER_AREA)
            else:
                if kind == "letters":
                    path = cache/"camera_4"/f"{i:04d}.jpg"
                else:
                    path = cache/f"{('macro','decision','goal')[i//120]}_{i%120:03d}.jpg"
                out = cv2.resize(cv2.imread(str(path)), (1280,720), interpolation=cv2.INTER_CUBIC)
            pipe.stdin.write(out.tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError(kind)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    stitch(args.cache, args.dest)
