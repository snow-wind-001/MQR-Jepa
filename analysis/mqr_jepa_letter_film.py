"""Assemble the MuJoCo playbacks, telemetry, Mandarin narration and subtitles.

All moving robot images are projections of measured simulation trajectories.
The plot is the actual latent cost vector for A in the central trial.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mqr_jepa_letter_story import caption

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/results/mqr_jepa_v4/letters"
FPS = 25
WALL = 440
END = WALL + 725
BG = "#09131F"
LIGHT = "#F4F7FA"
GRAY = "#A9BBCE"
FAINT = "#304359"
TEAL = "#5DE4C4"
AMBER = "#FFD063"
RED = "#FF8F7D"
FADE = "#122335"
LATIN = "/usr/share/fonts/truetype/lato/Lato-Heavy.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-{}.ttc"


@lru_cache(maxsize=64)
def font(size: int, style: str) -> ImageFont.FreeTypeFont:
    if style in ("num", "mono"):
        return ImageFont.truetype(LATIN if style == "num" else MONO, size)
    return ImageFont.truetype(CJK.format("Bold" if style == "b" else "Regular"), size, index=2)


@lru_cache(maxsize=384)
def lettering(text: str, size: int, style: str) -> Image.Image:
    face = font(size, style)
    x, y, w, h = face.getbbox(text)
    mask = Image.new("L", (max(1, w - x + 2), max(1, h - y + 2)))
    ImageDraw.Draw(mask).text((1 - x, 1 - y), text, font=face, fill=255)
    return mask


def ease(v: float) -> float:
    u = max(0., min(1., v))
    return u * u * (3 - 2 * u)


def crop(im: np.ndarray, w: int, h: int, zoom: float = 1., centre: float = .5) -> Image.Image:
    ih, iw = im.shape[:2]
    scale = min(iw / w, ih / h) / zoom
    sw, sh = round(w * scale), round(h * scale)
    x, y = (iw - sw) // 2, int((ih - sh) * centre)
    data = cv2.resize(im[y:y + sh, x:x + sw], (w, h), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(data)


class Film:
    def __init__(self, cache: Path, data: Path, portrait: bool):
        self.cache, self.p = cache, portrait
        self.w, self.h = (1080, 1920) if portrait else (1920, 1080)
        self.c = self.w // 2
        self.rows = json.loads((data / "film_ring.json").read_text())["rows"]
        self.test = {name: json.loads((data / f"test_{name}.json").read_text())["summary"]
                     for name in ("ring", "clear", "geometry", "cache")}
        self.cost = np.load(cache / "cost.npy")
        self.turn = self.rows[4]["moves"][0]["turn"]
        if not np.isclose(self.turn, np.linspace(-1.36, 1.36, len(self.cost))[self.cost.argmin()]):
            raise ValueError("The displayed choice differs from the action")
        pitch = np.array([r["final"]["gaps_mm"] for r in self.rows])
        self.pitch = np.mean(abs(pitch - 89))
        self.hits = sum(r["sorted_and_lifted"] for r in self.rows)
        if self.hits != 9 or round(self.pitch, 2) != .39 or self.test["clear"]["precise"] != 0:
            raise ValueError("Narration requires rechecking for these results")
        # A restrained navy field with thin drafting lines.
        self.paper = Image.new("RGB", (self.w, self.h), BG)
        paint = ImageDraw.Draw(self.paper)
        for i in range(0, self.h, 64):
            paint.line((0, i, self.w, i), fill="#0D1A29")
        for i in range(0, self.w, 64):
            paint.line((i, 0, i, self.h), fill="#0D1A29")

    @lru_cache(maxsize=18)
    def image(self, file: str) -> np.ndarray:
        im = cv2.imread(str(self.cache / file))
        if im is None:
            raise FileNotFoundError(file)
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def label(self, x: int, y: int, value: str, size: int, color: str = LIGHT,
              style: str = "b", anchor: str = "l", cap: int = 2000) -> None:
        mask = lettering(str(value), size, style)
        if mask.width > cap:
            mask = lettering(str(value), max(12, int(size * cap / mask.width)), style)
        x = round(x - (mask.width // 2 if anchor == "c" else mask.width if anchor == "r" else 0))
        y = round(y - mask.height // 2)
        self.canvas.paste(color, (x, y, x + mask.width, y + mask.height), mask)

    def paste(self, file: str, x: int, y: int, w: int, h: int,
              zoom: float = 1., centre: float = .5) -> None:
        self.canvas.paste(crop(self.image(file), w, h, zoom, centre), (x, y))

    def tag(self, x: int, y: int, text: str, color: str = TEAL, size: int = 25) -> None:
        width = lettering(text, size, "b").width + 32
        self.pen.rounded_rectangle((x, y, x + width, y + size + 23), fill=BG, radius=7)
        self.label(x + 16, y + (size + 23) // 2, text, size, color)

    def header(self, section: str, number: str) -> None:
        x, y = (46, 76) if self.p else (60, 53)
        self.pen.rectangle((x, y - 14, x + 7, y + 14), TEAL)
        self.label(x + 22, y, "MQR-JEPA", 32, LIGHT, "num")
        self.label(x + 212, y, "具身智能实验", 25, GRAY, "r")
        self.label(self.w - x, y, f"{number}   /   {section}", 26, TEAL, "b", "r")
        self.pen.line((x, y + 39, self.w - x, y + 39), FAINT, 2)

    def footer(self, frame: int) -> None:
        text = caption(frame / FPS)
        if text:
            self.label(self.c, 1758 if self.p else 1020, text, 46 if self.p else 42,
                       LIGHT, "b", "c", self.w - 95)
        if self.p:
            self.label(46, 1833, "MuJoCo 3.3.7    /    PiPER", 24, GRAY, "num")
            self.label(1034, 1833, f"00:{frame // 25:02d}  /  01:00", 23, GRAY, "mono", "r")
        self.pen.rectangle((0, self.h - 7, round(self.w * (frame + 1) / 1500), self.h - 1), TEAL)

    def opening(self, f: int) -> None:
        self.header("双臂抓放", "01")
        if self.p:
            self.label(44, 242, "机械臂能把字母", 96)
            self.label(44, 375, "摆多齐？", 116, TEAL)
            self.paste(f"macro_{f:03d}.jpg", 0, 493, 1080, 801)
            self.tag(38, 525, "05   /   夹取特写")
            self.label(52, 1408, "9", 100, AMBER, "num")
            self.label(130, 1418, "种开局", 43)
            self.label(422, 1408, "4", 100, AMBER, "num")
            self.label(505, 1418, "个字母", 43)
            self.label(784, 1408, "2", 100, AMBER, "num")
            self.label(866, 1418, "只手臂", 43)
            self.label(54, 1540, "MuJoCo 物理仿真   /   双臂交替操作", 35, GRAY, "r")
        else:
            self.paste(f"macro_{f:03d}.jpg", 716, 147, 1144, 768)
            self.tag(744, 175, "05   /   夹取特写")
            self.label(55, 239, "双臂  ×  视觉记忆", 36, TEAL)
            self.label(49, 410, "四个字母", 115)
            self.label(49, 558, "能摆多齐？", 113, TEAL)
            self.label(58, 742, "9 种开局    /    同一套模型", 39)
            self.label(58, 837, "MuJoCo 3.3.7    ·    PiPER", 32, GRAY, "num")
        y = 1288 if self.p else 910
        x = 0 if self.p else 716
        self.pen.rectangle((x, y, x + round((1080 if self.p else 1144) * (f + 1) / 120), y + 5), AMBER)

    def goal(self, f: int) -> None:
        self.header("摆放目标", "01")
        t = ease(f / 45)
        if self.p:
            self.label(48, 267, "拼出 JEPA", 105)
            self.label(48, 387, "方向一致，间距相等", 50, TEAL)
            self.paste(f"goal_{f:03d}.jpg", 0, 525, 1080, 608)
            x, y = 55, 1322
            self.label(52, 1515, "测量相邻字母的中心距", 41, GRAY)
        else:
            self.label(60, 255, "拼出 JEPA", 96)
            self.label(63, 388, "方向一致，间距相等", 46, TEAL)
            x, y = 65, 625
            self.label(62, 782, "相邻字母的目标中心距", 33, GRAY, "r")
            self.paste(f"goal_{f:03d}.jpg", 656, 173, 1204, 700)
        self.label(x, y, "89", 160, AMBER, "num")
        self.label(x + 215, y + 25, "mm", 74, AMBER, "num")
        x = 430 if self.p else 70
        y = 1342 if self.p else 874
        stop = x + round((560 if self.p else 472) * t)
        self.pen.line((x, y, stop, y), TEAL, 4)
        for i in range(21):
            pos = x + i * (28 if self.p else 23)
            if pos <= stop:
                self.pen.line((pos, y - (43 if i % 5 == 0 else 21), pos, y + 3), TEAL, 3)

    def sensors(self, f: int) -> None:
        self.header("三路 RGB-D", "02")
        self.label(48 if self.p else 60, 215 if self.p else 179, "从全桌定位到近处复核", 60 if self.p else 64)
        for i, (name, title, sec) in enumerate((("head", "顶部", "0.85"), ("Lwrist", "左腕", "2.05"),
                                                ("Rwrist", "右腕", "8.80"))):
            if self.p:
                x, y, w, h = 45, 378 + i * 437, 486, 365
                self.label(x, y - 39, title + "     /     " + sec + " s", 29, TEAL if f >= i * 26 else GRAY)
                self.paste(name + ".png", x, y, w, h)
                self.paste(name + "_depth.png", 549, y, w, h)
            else:
                x, y, w, h = 60 + i * 606, 298, 588, 322
                self.label(x, y - 35, title + "     /     " + sec + " s", 28, TEAL if f >= i * 26 else GRAY)
                self.paste(name + ".png", x, y, w, h)
                self.paste(name + "_depth.png", x, y + h + 9, w, h)
            if 0 <= f - i * 26 < 26:
                dx = round(w * (f - i * 26) / 26.)
                self.pen.line((x + dx, y, x + dx, y + h), TEAL, 3)
        if self.p:
            self.label(45, 1646, "彩色图像", 30, GRAY, "r")
            self.label(549, 1646, "深度图    近黄远紫", 30, GRAY, "r")
        else:
            self.tag(78, 314, "RGB", LIGHT, 21)
            self.tag(78, 645, "深度图    近黄远紫", LIGHT, 21)

    def graph(self, f: int, x: int, y: int, w: int, h: int) -> None:
        """Plot the true 545-point action-ranking curve in log scale."""
        loss = np.log10(np.maximum(1e-12, self.cost))
        v = (loss - loss.min()) / np.ptp(loss)
        pts = [(round(x + i * w / (len(loss) - 1)), int(y + h - h * a)) for i, a in enumerate(v)]
        for j in range(5):
            self.pen.line((x, y + j * h // 4, x + w, y + j * h // 4), FAINT, 2)
        n = max(2, round(len(pts) * ease((f + 5) / 75)))
        self.pen.line(pts[:n], TEAL, 5, joint="curve")
        j = min(n - 1, int(np.argmin(self.cost)))
        a, b = pts[j]
        self.pen.ellipse((a - 10, b - 10, a + 10, b + 10), fill=AMBER)
        if n > np.argmin(self.cost):
            self.pen.line((a, y + 24, a, b - 16), AMBER, 2)
            self.label(a - 15, y + 43, f"+{np.rad2deg(self.turn):.1f}°", 47, AMBER, "num", "r")
        for i, val in enumerate(["−78°", "0°", "+78°"]):
            self.label(x + w * i // 2, y + h + 41, val, 26, GRAY, "num", "c")
        self.label(x, y - 51, "预测与目标的表征误差   /   对数刻度", 27, GRAY, "r")

    def decision(self, f: int) -> None:
        self.header("模型决策", "03")
        if self.p:
            self.label(44, 235, "手腕转多少？", 85)
            self.label(47, 359, "第 05 组  /  黄色 A", 41, AMBER)
            self.paste(f"decision_{f:03d}.jpg", 0, 459, 1080, 607)
            self.tag(32, 486, "慢放   0.75×")
            self.graph(f, 93, 1233, 892, 213)
            self.label(45, 1610, "比较 545 个角度，选取曲线最低点", 41)
        else:
            self.label(60, 199, "手腕转多少？", 75)
            self.label(65, 315, "第 05 组    /    黄色 A", 36, AMBER)
            self.paste(f"decision_{f:03d}.jpg", 60, 398, 930, 523)
            self.tag(80, 418, "慢放   0.75×")
            self.label(1070, 233, "545", 111, TEAL, "num")
            self.label(1301, 260, "个候选转角", 47)
            self.graph(f, 1108, 485, 694, 233)
            self.label(1074, 877, "选取曲线最低点，发出转动指令", 41)

    def wall(self, k: int) -> None:
        at = k / FPS
        selected = self.rows[4]["moves"]
        current = next((m for m in selected if m["start"] <= 20 * at < m["stop"]), None)
        sheets = [self.image(f"camera_{i}/{k:04d}.jpg") for i in range(9)]
        headline = "九组乱序，同步抓放"
        if 10.4 <= at < 14.:
            headline = "MQR    /    正交环保留抓前朝向"
        elif 14. <= at < 18.:
            headline = "JEPA    /    预测松手后的朝向"
        elif 18. <= at < 21.6:
            headline = "动作选择    /    比较 545 个转角"
        elif 21.6 <= at < 25.6:
            headline = "小规模训练    /    1,500 步"
        elif 25.6 <= at < 28.:
            headline = "逆运动学    /    控制关节运动"
        if self.p:
            self.header("原速回放", "04")
            self.label(46, 199, headline, 63, cap=990)
            self.canvas.paste(crop(sheets[4], 1008, 502), (36, 287))
            self.tag(52, 304, "05   /   中央组放大", AMBER)
            x0, y0, w, h, gap = 36, 850, 332, 259, 6
            self.label(1040, 249, f"{at:05.2f} s", 24, GRAY, "mono", "r")
        else:
            self.label(30, 41, "MQR-JEPA", 34, TEAL, "num")
            self.label(246, 41, headline, 33)
            self.label(1045, 41, "MuJoCo    /    1× 原速", 26, GRAY, "r")
            self.label(1885, 41, f"{at:05.2f} s", 29, TEAL, "mono", "r")
            x0, y0, w, h, gap = 30, 81, 616, 288, 6
        for i, im in enumerate(sheets):
            x, y = x0 + i % 3 * (w + gap), y0 + i // 3 * (h + gap)
            self.canvas.paste(crop(im, w, h), (x, y))
            if i == 4:
                self.pen.rectangle((x, y, x + w - 1, y + h - 1), outline=AMBER, width=4)
            self.pen.rounded_rectangle((x + 9, y + 9, x + 61, y + 45), radius=5,
                                       fill=AMBER if i == 4 else BG)
            self.label(x + 35, y + 27, f"{i + 1:02d}", 24, BG if i == 4 else LIGHT, "num", "c")
        if current:
            arm = "左臂" if current["arm"] == "L" else "右臂"
            name = current["letter"]
            if at * 20 < current["lift"]:
                note = f"{arm}夹取 {name}"
            elif at * 20 < current["release"]:
                note = f"{arm}搬运 {name}     {np.rad2deg(current['applied']):+.1f}°"
            else:
                note = f"{arm}释放 {name}"
        else:
            note = "准备就绪" if at < 1 else "摆放结束"
        if self.p:
            self.label(48, 819, "中央组    /    " + note, 28, GRAY)
        else:
            self.label(1410, 41, "05    " + note, 26, AMBER)
        extent = 3 * w + 2 * gap
        self.pen.rectangle((x0, y0 - 6, x0 + int(extent * (k + 1) / 725), y0 - 3), TEAL)

    def result(self, f: int) -> None:
        self.header("实测间距", "05")
        if self.p:
            self.label(47, 235, "9 组全部达标", 85)
            self.label(50, 360, "36 次双指夹持并提起", 44, TEAL)
            x, y, w, h = 0, 493, 1080, 584
            a, b = 47, 1326
        else:
            self.label(53, 217, "9 组全部达标", 85)
            self.label(58, 342, "36 次双指夹持并提起", 38, TEAL)
            x, y, w, h = 641, 186, 1220, 655
            a, b = 60, 612
        self.paste("line.png", x, y, w, h)
        self.tag(x + 24, y + 24, "第 05 组实测", TEAL)
        measured = self.rows[4]["final"]["gaps_mm"]
        centres = np.r_[0., np.cumsum(measured)] - sum(measured) / 2
        scale = (w * 9 / 16) / (2 * np.tan(np.deg2rad(27.5 / 2)) * 530)
        xx = np.rint(x + w / 2 + scale * centres).astype(int)
        yy = int(y + h * .78)
        for i, p in enumerate(xx):
            if i < 3 and f >= 7 * i:
                q = xx[i + 1]
                self.pen.line((p, yy, q, yy), BG, 3)
                self.label((p + q) // 2, yy + 37, f"{measured[i]:.1f} mm", 31, BG, "num", "c")
                for t in (p, q):
                    self.pen.line((t, yy - 13, t, yy + 11), BG, 4)
        self.label(a, b, f"{self.pitch:.2f}", 156 if self.p else 146, AMBER, "num")
        self.label(a + (362 if self.p else 332), b + 23, "mm", 58, AMBER, "num")
        self.label(a, b + 140, "27 个间距的平均绝对误差", 37 if self.p else 36)
        self.label(a, b + 218, "目标中心距 89 mm   /   仿真测量", 29, GRAY, "r")

    def pair(self, f: int) -> None:
        self.header("同权重对照", "06")
        if self.p:
            self.label(43, 229, "清空记忆会怎样？", 76)
            x0, y0, w, h = 36, 370, 1008, 452
        else:
            self.label(57, 195, "清空记忆会怎样？", 78)
            self.label(1860, 206, "48 组独立测试    /    同一组起点示例", 32, GRAY, "r", "r")
            x0, y0, w, h = 60, 335, 888, 494
        for i, key in enumerate(["ring", "clear"]):
            x = x0 if self.p else x0 + 912 * i
            y = y0 + 636 * i if self.p else y0
            c = TEAL if i == 0 else RED
            self.paste(key + ".png", x, y, w, h, 1. + .052 * ease(f / 105))
            self.tag(x + 22, y + 20, "测试样本 01", LIGHT)
            self.label(x, y + h + 66, ("正常记忆", "清空历史")[i], 47, c)
            self.label(x + w - (0 if self.p else 40), y + h + 66, f"{self.test[key]['precise']} / 48", 61, c, "num", "r")
        if self.p:
            self.label(46, 1604, "同一起点示例   /   下方数字为 48 组总成绩", 31, GRAY)

    def end(self, f: int) -> None:
        self.header("实验边界", "06")
        if self.p:
            self.label(44, 228, "两帧缓存也能过关", 79)
            x0, y0, w, h = 39, 356, 1002, 536
            x, y, rw = 44, 1014, 994
        else:
            self.label(55, 197, "两帧缓存也能过关", 76)
            x0, y0, w, h = 58, 331, 1016, 572
            x, y, rw = 1149, 370, 701
        self.paste("end.png", x0, y0, w, h, 1. + .08 * ease(f / 105))
        for i, (key, name) in enumerate((("ring", "MQR-JEPA"), ("cache", "两帧特征缓存"), ("geometry", "几何控制"))):
            yy = y + i * 137
            color = TEAL if not i else LIGHT
            self.label(x, yy, name, 45, color, "num" if not i else "b")
            self.label(x + rw, yy, f"{self.test[key]['precise']} / 48", 52, color, "num", "r")
            self.pen.line((x, yy + 63, x + rw, yy + 63), FAINT, 2)
        self.label(x, y + 419, "静态桌面仿真    /    未验证真机迁移", 33, AMBER, "r")
        self.label(x, y + 497, "场景来源    rippuzzle / 11M-ACT", 28, GRAY, "r")

    def draw(self, frame: int) -> Image.Image:
        self.canvas = self.paper.copy()
        self.pen = ImageDraw.Draw(self.canvas)
        if frame < 120:
            self.opening(frame)
        elif frame < 220:
            self.goal(frame - 120)
        elif frame < 320:
            self.sensors(frame - 220)
        elif frame < WALL:
            self.decision(frame - 320)
        elif frame < END:
            self.wall(frame - WALL)
        elif frame < 1280:
            self.result(frame - END)
        elif frame < 1390:
            self.pair(frame - 1280)
        else:
            self.end(frame - 1390)
        self.footer(frame)
        return self.canvas

    def preview(self, folder: Path) -> None:
        frames = (42, 196, 280, 405, 484, 671, 1154, 1233, 1321, 1452)
        w, h = (360, 640) if self.p else (768, 432)
        cols = 5 if self.p else 2
        out = Image.new("RGB", (cols * w, h * (10 // cols)))
        for i, frame in enumerate(frames):
            im = self.draw(frame)
            out.paste(im.resize((w, h), Image.Resampling.LANCZOS), (w * (i % cols), h * (i // cols)))
        out.save(folder / ("preview_mobile.jpg" if self.p else "preview_wide.jpg"), quality=95)

    def export(self, folder: Path, version: str) -> None:
        """Encode scenes separately to permit safe resumption after an interruption."""
        temp = self.cache / version
        temp.mkdir(exist_ok=True)
        bounds = [0, 120, 220, 320, WALL, 590, 740, 890, 1040, END, 1280, 1390, 1500]
        parts = []
        for start, stop in zip(bounds, bounds[1:]):
            file = temp / f"clip_{start:04d}.mp4"
            parts.append(file)
            if file.exists():
                continue
            scratch = temp / f".part_{start:04d}.mp4"
            args = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{self.w}x{self.h}", "-framerate", str(FPS), "-i", "pipe:0",
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-threads", "8",
                    "-g", "50", "-crf", "15", "-movflags", "+faststart", str(scratch)]
            with subprocess.Popen(args, stdin=subprocess.PIPE) as pipe:
                for idx in range(start, stop):
                    pipe.stdin.write(self.draw(idx).tobytes())
                pipe.stdin.close()
                if pipe.wait():
                    raise RuntimeError(f"Video export failed at {start}")
            scratch.replace(file)
            print(version, stop, "/ 1500", flush=True)
        manifest = temp / "files.txt"
        manifest.write_text("".join(f"file '{f.name}'\n" for f in parts))
        name = "MQR-JEPA-portrait" if self.p else "MQR-JEPA-grid"
        joined = temp / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "1",
                        "-i", str(manifest), "-i", str(self.cache / "mix.wav"),
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "192k", "-ar", "48000", "-t", "60", "-movflags", "+faststart",
                        "-metadata", "title=MQR-JEPA  双臂能把字母摆多齐？", str(joined)], check=True)
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(joined, folder / joined.name)
        shutil.copyfile(self.cache / "MQR-JEPA.srt", folder / "MQR-JEPA.srt")
        self.draw(688).save(folder / (name + ".jpg"), quality=96)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--portrait", action="store_true")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--version", default="v1")
    args = p.parse_args()
    cv2.setNumThreads(1)
    studio = Film(args.cache, args.folder, args.portrait)
    if args.preview:
        studio.preview(args.cache)
    else:
        studio.export(args.folder / "media", args.version + ("_mobile" if args.portrait else "_wide"))
