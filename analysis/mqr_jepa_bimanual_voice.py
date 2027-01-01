"""Offline Mandarin voice, synchronized subtitles and measured speech timings."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import sherpa_onnx as so
import soundfile as sf
from scipy.signal import butter, sosfilt

from analysis.mqr_jepa_bimanual_story import EXPERIMENT, METHOD

RATE = 24000
SID = 9  # zf_007 in the v1.1-zh model metadata, standard Mandarin female voice.


def stamp(sample: int) -> str:
    ms = round(1000 * sample / RATE)
    return f"00:{ms//60000:02}:{ms//1000%60:02},{ms%1000:03}"


def pauses(x: np.ndarray, lines: list[str]) -> list[int]:
    """Align caption boundaries to pauses in a single continuous spoken paragraph."""
    hop = RATE//100
    energy = np.sqrt(np.mean(x[:len(x)//hop*hop].reshape(-1,hop)**2, axis=1))
    spans = np.where(np.diff(np.r_[False,energy < .009,False].astype(int)))[0].reshape(-1,2)
    gaps = [(int(a+b)//2, int(b-a)) for a,b in spans if b-a >= 6]
    lengths = [len(line.replace(" JEPA ", "杰帕").replace("JEPA", "杰帕").replace(" ",""))
               for line in lines]
    cuts = [0]
    for fraction in np.cumsum(lengths)[:-1] / sum(lengths):
        target = fraction*len(energy)
        near = [(abs(m-target)-min(30,d)*1.65,m) for m,d in gaps
                if abs(m-target)<128 and m*hop>cuts[-1]+RATE*.65]
        mid = min(near)[1] if near else int(round(target))
        cuts.append(int(mid)*hop)
    cuts.append(len(x))
    if min(np.diff(cuts)) <= 0:
        raise ValueError(lines)
    return cuts


def narrate(kokoro: Path, cache: Path, out: Path, film: str | None = None) -> None:
    kok = so.OfflineTtsKokoroModelConfig(
        model=str(kokoro/"model.onnx"), voices=str(kokoro/"voices.bin"),
        tokens=str(kokoro/"tokens.txt"),
        lexicon=",".join(str(kokoro/f) for f in ("lexicon-zh.txt", "lexicon-us-en.txt")))
    voice = so.OfflineTts(so.OfflineTtsConfig(
        model=so.OfflineTtsModelConfig(kokoro=kok, provider="cpu", num_threads=4)))
    out.mkdir(exist_ok=True, parents=True)
    cache.mkdir(exist_ok=True, parents=True)

    def render(text: str) -> np.ndarray:
        words = text.replace("JEPA", "杰帕").replace(" ", "")
        file = cache / (hashlib.sha256(f"zf007-1.065-{words}".encode()).hexdigest()[:16]+".wav")
        if not file.is_file():
            a = voice.generate(words, sid=SID, speed=1.065)
            sf.write(file, a.samples, a.sample_rate, subtype="FLOAT")
        x, rate = sf.read(file)
        assert rate == RATE
        s = np.flatnonzero(abs(x) > .007)
        return x[max(0, s.min()-1100):s.max()+2000]

    for name, story in [("method", METHOD), ("experiment", EXPERIMENT)]:
        if film and name != film:
            continue
        assert len(story) == 20
        track = np.zeros(300*RATE)
        cues, sub = [], []
        for j, part in enumerate(story):
            lines = part.split("|")
            # Keep coarticulation, pauses and cadence across the full paragraph.
            clip = render("".join(lines))
            seconds = len(clip)/RATE
            tempo = max(.955, seconds/14.38)
            print(name, j, round(seconds,2), round(tempo,3), flush=True)
            if abs(tempo-1.) > .01:
                buf = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar",
                                      str(RATE), "-ac", "1", "-i", "-", "-af", f"atempo={tempo}",
                                      "-f", "f32le", "-"], input=clip.astype("<f4").tobytes(),
                                     stdout=subprocess.PIPE, check=True).stdout
                clip = np.frombuffer(buf, dtype="<f4")
            a = sosfilt(butter(2, 72, btype="highpass", fs=RATE, output="sos"), clip)
            a *= .13/np.sqrt(np.mean(a*a))
            a = .80*np.tanh(a/.80)
            a[:180] *= np.linspace(0,1,180)
            a[-300:] *= np.linspace(1,0,300)
            rest = 15*RATE - len(a)
            assert rest > 0
            pos = j*15*RATE + min(rest//2, int(.66*RATE))
            track[pos:pos+len(a)] = a
            cuts = pauses(a, lines)
            for line, lo, hi in zip(lines,cuts,cuts[1:]):
                cues.append([(pos+lo)/RATE,(pos+hi)/RATE,line])
                sub.append(f"{len(cues)}\n{stamp(pos+lo)} --> {stamp(pos+hi)}\n{line}\n")
        sf.write(cache/f"{name}.wav", track, RATE)
        (cache/f"{name}.json").write_text(json.dumps(cues, ensure_ascii=False))
        (out/f"{name}.srt").write_text("\n".join(sub))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kokoro", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--film", choices=("method", "experiment"))
    args = p.parse_args()
    narrate(args.kokoro, args.cache, args.out, args.film)
