"""Validate the deliverable, decode both repository links, and produce covers."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from analysis.mqr_jepa_bimanual_film import INK, PAPER, GREEN, AMBER, ICE, ORG, REPOS, label
from analysis.mqr_jepa_bimanual_story import METHOD, EXPERIMENT


def extract(video: cv2.VideoCapture, sec: float) -> Image.Image:
    video.set(cv2.CAP_PROP_POS_FRAMES, round(sec*25))
    ok, frame = video.read()
    assert ok and frame.std() > 14
    return Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))


def cover(folder: Path) -> None:
    cap = cv2.VideoCapture(str(folder/"experiment.mp4"))
    for name in ("method", "experiment"):
        im = Image.new("RGB",(1280,720), INK)
        for i,t in enumerate((54,84,123,156)):
            img = extract(cap,t).crop((136,59,1144,626)) if i else extract(cap,t).crop((42,135,764,541))
            im.paste(img.resize((336,189),Image.Resampling.LANCZOS),(557+344*(i%2),157+197*(i//2)))
        label(im,54,91,"MQR-JEPA    /    "+("方法篇" if name == "method" else "实验篇"),30,GREEN)
        text = (("机器人如何","记住动作？","正交记忆  ·  在线校准") if name=="method"
                else ("两只机械手","四项任务","抓取  ·  叠放  ·  搬运  ·  回正"))
        label(im,47,259,text[0],73,PAPER)
        label(im,47,366,text[1],79,AMBER)
        label(im,52,485,text[2],29,ICE)
        ImageDraw.Draw(im).line((54,590,1228,590),fill=ICE,width=1)
        label(im,53,644,"MuJoCo    /    双臂操作仿真",24,PAPER)
        label(im,1229,644,"05:00     •     中文解说",23,GREEN,"b","r")
        im.save(folder/(name+".jpg"),quality=95)
    cap.release()


def check(path: Path) -> dict:
    data = json.loads(subprocess.check_output(
        ["ffprobe","-v","error","-show_streams","-of","json",str(path)]))
    v,a = data["streams"]
    assert (v["codec_name"],v["width"],v["height"],v["r_frame_rate"],int(v["nb_frames"])) == (
        "h264",1280,720,"25/1",7500)
    assert a["codec_name"] == "aac" and abs(float(a["duration"])-300.) < .05
    assert abs(float(v["duration"])-300.) < .01
    cap = cv2.VideoCapture(str(path))
    for t in range(6,300,15):
        extract(cap,t)
    links = []
    for x in (338,941):
        qr = np.asarray(extract(cap,276).crop((x-146,161,x+146,453)))
        links.append(cv2.QRCodeDetector().detectAndDecode(qr)[0])
    cap.release()
    if links != ["https://"+ORG+repo for repo in REPOS]:
        raise ValueError(links)
    audio = subprocess.check_output(["ffmpeg","-v","error","-xerror","-i",str(path),
                                     "-map","0:v","-f","null","/dev/null","-map","0:a",
                                     "-ac","1","-ar","16000","-f","f32le","pipe:1"])
    samples = np.frombuffer(audio,dtype="<f4")[:300*16000].reshape(20,-1)
    assert np.all(np.mean(samples**2,axis=1) > .001)
    subs = path.with_suffix(".srt").read_text().splitlines()[2::4]
    lines = METHOD if path.stem == "method" else EXPERIMENT
    assert subs == "|".join(lines).split("|")
    assert not any(re.search(r"J\s+E\s+P\s+A",line) for line in subs)
    return dict(seconds=300, frames=7500, size=path.stat().st_size, links=links,
                captions=len(subs), sha256=sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    folder = args.folder
    results = {k:check(folder/f"{k}.mp4") for k in ("method","experiment")}
    if args.write:
        cover(folder)
        (folder/"video_audit.json").write_text(json.dumps(results,indent=2)+"\n")
    elif results != json.loads((folder/"video_audit.json").read_text()):
        raise ValueError("Deliverable mismatch")
    print(results)
