"""Local Mandarin narration with original, procedurally synthesised sound design."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt
import soundfile as sf

from mqr_jepa_letter_story import LINES, srt

RATE = 48000
LENGTH = 60 * RATE


def narrate(kokoro: Path, cache: Path) -> np.ndarray:
    import sherpa_onnx as so

    kok = so.OfflineTtsKokoroModelConfig(
        model=str(kokoro / "model.onnx"), voices=str(kokoro / "voices.bin"),
        tokens=str(kokoro / "tokens.txt"),
        lexicon=",".join(str(kokoro / name) for name in ("lexicon-zh.txt", "lexicon-us-en.txt")))
    config = so.OfflineTtsConfig(
        model=so.OfflineTtsModelConfig(kokoro=kok, provider="cpu", num_threads=3))
    voice = so.OfflineTts(config)
    full = np.zeros(LENGTH)
    for i, (start, end, title, read) in enumerate(LINES):
        words = read or (title if title.endswith("？") else title + "。")
        key = hashlib.sha256(words.encode()).hexdigest()[:12]
        path = cache / f"line_58_{key}.wav"
        if not path.is_file():
            result = voice.generate(words, sid=58, speed=1.)
            sf.write(path, result.samples, result.sample_rate, subtype="FLOAT")
        sound, sr = sf.read(path)
        t = np.flatnonzero(abs(sound) > .008)
        sound = sound[max(0, t.min() - int(.055 * sr)):t.max() + int(.09 * sr)]
        fac = max(.96, len(sound) / (sr * (end - start - .04)))
        if fac > .985:
            buf = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "f32le",
                                  "-ar", str(sr), "-ac", "1", "-i", "pipe:0", "-af", f"atempo={fac}",
                                  "-f", "f32le", "-ar", str(RATE), "pipe:1"], check=True,
                                 input=sound.astype("<f4").tobytes(), stdout=subprocess.PIPE).stdout
            sound = np.frombuffer(buf, dtype="<f4").astype(float)
        else:
            sound = resample_poly(sound, RATE, sr)
        print(i, words, "speed", round(max(fac, 1.), 3), "duration", round(len(sound) / RATE, 3), flush=True)
        sound = sosfilt(butter(2, 80, btype="highpass", fs=RATE, output="sos"), sound)
        sound *= .140 / np.sqrt(np.mean(sound**2))
        sound = .76 * np.tanh(sound / .76)
        sound[:240] *= np.linspace(0, 1, 240)
        sound[-480:] *= np.linspace(1, 0, 480)
        begin = round(start * RATE)
        full[begin:begin + len(sound)] += sound
    return full


def score() -> np.ndarray:
    """A quiet electronic pulse, resonant glass and short simulated servo cues."""
    bed = np.zeros((LENGTH, 2))
    gen = np.random.default_rng(6517)
    tau = 2 * np.pi

    def mix(at: float, x: np.ndarray, pan: float = 0.) -> None:
        i = round(at * RATE)
        n = min(len(x), LENGTH - i)
        if n > 0:
            bed[i:i + n] += x[:n, None] * np.sqrt([1 - pan, 1 + pan])

    def tone(at: float, hz: float, length: float, gain: float, pan: float, attack: float = .008) -> None:
        t = np.arange(round(RATE * length)) / RATE
        env = (1. - np.exp(-t / attack)) * np.exp(-4.3 * t / length)
        u = tau * hz * t
        note = np.sin(u + .3 * np.sin(2.003 * u)) + .16 * np.sin(2.999 * u)
        mix(at, note * env * gain, pan)

    for i in range(25):
        at = 2.4 * i
        root = (110., 82.4069, 97.9989, 73.4162, 87.3071)[i % 5]
        tone(at, root, 2.39, .032, -.10, .045)
        for j, ratio in enumerate((2., 3., 4.5, 6.)):
            tone(at + j * .05, root * ratio, 3.1, .009, (j - 1.5) / 2, .21)
        for j in range(4):
            b = at + .6 * j
            if b > 57.65:
                break
            t = np.arange(int(.22 * RATE)) / RATE
            if j in (0, 2) or 17.5 <= b <= 46.5:
                mix(b, .067 * np.sin(tau * (53 * t + 2.15 * (1. - np.exp(-46 * t)))) *
                    np.exp(-20 * t) * np.minimum(t / .004, 1.))
            noise = np.diff(gen.normal(size=len(t) + 1))
            mix(b + .3, .003 * noise * np.exp(-75 * t), (-1) ** j * .44)
        if 3 <= i < 20:
            for j, r in enumerate((6., 4., 3., 4.5)):
                if (i + j) % 3 != 0:
                    tone(at + j * .6 + .15, root * r, .8, .013, (-1) ** j * .41)
    for k in (0., 4.8, 8.8, 12.8, 17.6, 46.6, 51.2, 55.6):
        tone(k, 660., .5, .023, .25)
        tone(k + .075, 990., .46, .014, -.2)
    # Soft foley at the corresponding clamp and release times, no recorded
    # robot sound is available in the simulator.
    for t0 in (-2., 17.6, 24.35, 31.1, 37.85):
        for s in (2.89, 5.73):
            t = np.arange(int(.12 * RATE)) / RATE
            noise = sosfilt(butter(2, 3000, fs=RATE, output="sos"), gen.normal(size=len(t)))
            mix(t0 + s, (.08 * noise + .034 * np.sin(2 * np.pi * 470 * t)) * np.exp(-56 * t))
    bed[-int(1.6 * RATE):] *= np.linspace(1, 0, int(1.6 * RATE))[:, None]
    return bed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--kokoro", type=Path, required=True)
    args = p.parse_args()
    speech = narrate(args.kokoro, args.cache)
    sf.write(args.cache / "speech.wav", speech, RATE)
    sf.write(args.cache / "mix.wav", speech[:, None] + score() * .79, RATE, subtype="PCM_24")
    (args.cache / "MQR-JEPA.srt").write_text(srt(), encoding="utf-8")
